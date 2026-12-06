from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pymupdf
from fastapi.testclient import TestClient

from services.ingestion import main as ingestion_main
from services.ingestion import pipeline as ingestion_pipeline


class FakeQdrant:
    def __init__(self) -> None:
        self.points: list[SimpleNamespace] = []
        self.scroll_kwargs: dict[str, object] | None = None

    def scroll(self, **kwargs):
        self.scroll_kwargs = kwargs
        return self.points, None

    def get_collection(self, name: str):
        return SimpleNamespace(name=name)

    def close(self) -> None:
        pass


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    qdrant = FakeQdrant()
    ingest_mock = AsyncMock(
        return_value={
            "status": "indexed",
            "doc_id": "doc-1",
            "doc_name": "policy.pdf",
            "chunks": 2,
        }
    )
    monkeypatch.setattr(ingestion_main, "load_tokenizer", lambda: object())
    monkeypatch.setattr(
        ingestion_main,
        "QdrantClient",
        lambda url, timeout: qdrant,
    )
    monkeypatch.setattr(
        ingestion_pipeline,
        "ingest_single_pdf",
        ingest_mock,
    )
    monkeypatch.setattr(ingestion_main, "QDRANT_COLLECTION", "policies_test")

    with TestClient(ingestion_main.app) as test_client:
        yield test_client, qdrant, ingest_mock


def test_ingest_fake_pdf(client) -> None:
    test_client, _, ingest_mock = client

    response = test_client.post(
        "/ingest",
        files={"file": ("fake.pdf", b"This is a text file, not a PDF.", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json() == {"error_code": "invalid_pdf"}
    ingest_mock.assert_not_awaited()
    assert test_client.get("/health").status_code == 200


def test_ingest_no_file(client) -> None:
    test_client, _, ingest_mock = client

    response = test_client.post("/ingest")

    assert response.status_code == 422
    ingest_mock.assert_not_awaited()


def test_health_after_error(client) -> None:
    test_client, _, ingest_mock = client
    ingest_mock.return_value = {
        "status": "failed",
        "doc_id": "doc-1",
        "error": "invalid or corrupt PDF",
    }

    failed = test_client.post(
        "/ingest",
        files={"file": ("policy.pdf", b"%PDF-1.7\ninvalid", "application/pdf")},
    )

    assert failed.status_code == 400
    assert failed.json()["status"] == "failed"
    assert test_client.get("/health").status_code == 200


def test_ingest_validates_extension_and_size(client, monkeypatch: pytest.MonkeyPatch) -> None:
    test_client, _, ingest_mock = client
    invalid_extension = test_client.post(
        "/ingest",
        files={"file": ("policy.txt", b"%PDF-1.7", "application/pdf")},
    )
    assert invalid_extension.status_code == 400
    assert invalid_extension.json() == {
        "error_code": "invalid_extension",
        "message": "only .pdf allowed",
    }

    monkeypatch.setattr(ingestion_main, "MAX_UPLOAD_BYTES", 4)
    oversized = test_client.post(
        "/ingest",
        files={"file": ("policy.pdf", b"%PDFx", "application/pdf")},
    )
    assert oversized.status_code == 413
    assert oversized.json() == {"error_code": "file_too_large"}
    ingest_mock.assert_not_awaited()


def test_ingest_folder_aggregates_partial_results(client, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    test_client, _, ingest_mock = client
    folder = tmp_path / "pdfs"
    folder.mkdir()
    for filename in ("a.pdf", "b.pdf", "c.pdf", "ignored.txt"):
        (folder / filename).write_bytes(b"test")
    monkeypatch.setenv("INGESTION_FOLDER", str(folder))

    async def ingest_by_name(pdf_path: Path, *args):
        if pdf_path.name == "a.pdf":
            return {"status": "indexed", "doc_id": "doc-a", "chunks": 1}
        if pdf_path.name == "b.pdf":
            return {"status": "duplicate", "doc_id": "doc-b", "chunks": 0}
        return {"status": "failed", "doc_id": "doc-c", "error": "parse error"}

    ingest_mock.side_effect = ingest_by_name
    default_pattern_response = test_client.post("/ingest/folder")
    response = test_client.post("/ingest/folder", json={"pattern": "b*.pdf"})

    assert default_pattern_response.status_code == 200
    assert len(default_pattern_response.json()["indexed"]) == 1
    assert response.status_code == 200
    body = response.json()
    assert body["indexed"] == []
    assert [item["doc_name"] for item in body["duplicates"]] == ["b.pdf"]
    assert body["failed"] == []
    assert ingest_mock.await_count == 4


def test_documents_groups_points_from_policy_collection(client) -> None:
    test_client, qdrant, _ = client
    qdrant.points = [
        SimpleNamespace(
            payload={
                "doc_id": "doc-a",
                "doc_name": "policy-a.pdf",
                "page": 1,
                "ingested_at": "2026-12-04T10:00:00+00:00",
            }
        ),
        SimpleNamespace(
            payload={
                "doc_id": "doc-a",
                "doc_name": "policy-a.pdf",
                "page": 3,
                "ingested_at": "2026-12-04T10:00:00+00:00",
            }
        ),
        SimpleNamespace(
            payload={
                "doc_id": "doc-b",
                "doc_name": "policy-b.pdf",
                "page": 2,
                "ingested_at": "2026-12-04T11:00:00+00:00",
            }
        ),
    ]

    response = test_client.get("/documents")

    assert response.status_code == 200
    assert response.json() == {
        "documents": [
            {
                "doc_id": "doc-a",
                "doc_name": "policy-a.pdf",
                "page_count": 3,
                "chunk_count": 2,
                "ingested_at": "2026-12-04T10:00:00+00:00",
            },
            {
                "doc_id": "doc-b",
                "doc_name": "policy-b.pdf",
                "page_count": 2,
                "chunk_count": 1,
                "ingested_at": "2026-12-04T11:00:00+00:00",
            },
        ]
    }
    assert qdrant.scroll_kwargs == {
        "collection_name": "policies_test",
        "limit": 10_000,
        "with_payload": ["doc_id", "doc_name", "page", "ingested_at"],
    }


def test_ingest_scanned_pdf_reports_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf_path)

    class EmptyQdrant:
        def __init__(self) -> None:
            self.upsert_calls: list[dict[str, object]] = []

        def scroll(self, *args, **kwargs):
            return [], None

        def upsert(self, **kwargs) -> None:
            self.upsert_calls.append(kwargs)

    qdrant = EmptyQdrant()
    monkeypatch.setattr(
        ingestion_pipeline,
        "_get_qdrant_client",
        lambda qdrant_url: qdrant,
    )
    monkeypatch.setattr(
        ingestion_pipeline,
        "_tokenizer",
        lambda text, add_special_tokens=False: {"input_ids": []},
    )

    result = asyncio.run(
        ingestion_pipeline.ingest_single_pdf(
            pdf_path,
            embedding_url="http://embedding",
            qdrant_url="http://qdrant",
            collection="policies_test",
            chunk_size=512,
            overlap=51,
            request_id="scanned-pdf-test",
        )
    )

    assert result["status"] == "failed"
    assert "scanned" in result["error"].lower()
    assert result["chunks"] == 0
    assert qdrant.upsert_calls == []


def test_payload_has_citation_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    class CapturingQdrant:
        def __init__(self) -> None:
            self.points: list[object] = []

        def upsert(self, *, points, **kwargs) -> None:
            self.points.extend(points)

    qdrant = CapturingQdrant()
    monkeypatch.setattr(
        ingestion_pipeline,
        "_get_qdrant_client",
        lambda qdrant_url: qdrant,
    )
    chunks = [
        {
            "page": page,
            "section": "Coverage",
            "chunk_index": index,
            "text": f"Policy text {index}",
        }
        for index, page in enumerate((1, 2))
    ]

    upserted_count = asyncio.run(
        ingestion_pipeline.upsert_chunks(
            chunks,
            [[0.1, 0.2], [0.3, 0.4]],
            {
                "doc_id": "doc-1",
                "doc_name": "policy.pdf",
                "chunk_size": 512,
                "overlap": 51,
            },
            qdrant_url="http://qdrant",
            collection="policies_test",
        )
    )

    assert upserted_count == 2
    assert len(qdrant.points) == 2
    for point in qdrant.points:
        payload = point.payload
        assert payload["doc_name"] == "policy.pdf"
        assert payload["source_file"] == payload["doc_name"]


def test_embed_batch_uses_configured_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous_batch_size = ingestion_pipeline.DEFAULT_EMBED_BATCH
    monkeypatch.setattr(
        ingestion_pipeline,
        "DEFAULT_EMBED_BATCH",
        previous_batch_size,
    )
    monkeypatch.setenv("INGESTION_EMBED_BATCH", "16")
    importlib.reload(ingestion_pipeline)

    batches: list[list[str]] = []

    class FakeResponse:
        def __init__(self, batch_size: int) -> None:
            self.batch_size = batch_size

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, list[list[float]]]:
            return {"embeddings": [[1.0] for _ in range(self.batch_size)]}

    class FakeAsyncClient:
        def __init__(self, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback) -> None:
            pass

        async def post(self, url: str, *, json: dict, timeout: int) -> FakeResponse:
            texts = json["texts"]
            batches.append(texts)
            return FakeResponse(len(texts))

    monkeypatch.setattr(
        ingestion_pipeline.httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    embeddings = asyncio.run(
        ingestion_pipeline.embed_batch(
            [f"text-{index}" for index in range(40)],
            "http://embedding",
            "batch-test",
        )
    )

    assert [len(batch) for batch in batches] == [16, 16, 8]
    assert len(embeddings) == 40
