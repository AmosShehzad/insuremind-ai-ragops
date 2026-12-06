import hashlib

import pytest
from fastapi.testclient import TestClient

from services.embedding import main as embedding_main


class FakeVector:
    def __init__(self, value: float):
        self.value = value

    def tolist(self) -> list[float]:
        return [self.value] + [0.0] * 383


class FakeTextEmbedding:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.embedded_texts: list[str] = []

    def embed(self, texts: list[str]):
        for text in texts:
            self.embedded_texts.append(text)
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            yield FakeVector(float(int.from_bytes(digest[:4], "big")))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(embedding_main, "TextEmbedding", FakeTextEmbedding)
    with TestClient(embedding_main.app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "BAAI/bge-small-en-v1.5",
        "dim": 384,
    }


def test_model_is_warmed_during_startup(client: TestClient) -> None:
    model = embedding_main.app.state.model

    assert client.get("/health").status_code == 200
    assert model.embedded_texts == ["InsureMind embedding warmup."]


def test_embed_passage(client: TestClient) -> None:
    response = client.post(
        "/embed",
        json={"texts": ["A passage from the policy."], "kind": "passage"},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["embeddings"]) == 1
    assert len(body["embeddings"][0]) == 384
    assert body["model"] == "BAAI/bge-small-en-v1.5"
    assert body["dim"] == 384


def test_embed_query_prefix_differs(client: TestClient) -> None:
    text = "A passage from the policy."
    query = client.post("/embed", json={"texts": [text], "kind": "query"})
    passage = client.post("/embed", json={"texts": [text], "kind": "passage"})

    assert query.status_code == passage.status_code == 200
    assert query.json()["embeddings"][0] != passage.json()["embeddings"][0]


def test_embed_too_many(client: TestClient) -> None:
    response = client.post(
        "/embed",
        json={"texts": ["policy"] * 65, "kind": "passage"},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "too_many_texts"


def test_metrics(client: TestClient) -> None:
    client.post("/embed", json={"texts": ["policy"], "kind": "passage"})

    response = client.get("/metrics")
    metrics_text = response.text

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'embedding_requests_total{kind="passage"}' in metrics_text
    assert 'embedding_latency_seconds_bucket{kind="passage"' in metrics_text
    assert 'embedding_texts_total{kind="passage"}' in metrics_text


@pytest.mark.parametrize(
    ("payload", "error_code"),
    [
        ({"texts": [], "kind": "passage"}, "empty_texts"),
        ({"texts": ["policy"], "kind": "unknown"}, "invalid_kind"),
    ],
)
def test_embed_validation_errors(
    client: TestClient, payload: dict[str, object], error_code: str
) -> None:
    response = client.post("/embed", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"] == error_code
