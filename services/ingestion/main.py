from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import time
import uuid

from fastapi import Body, FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from pydantic import BaseModel

from shared.logging_utils import get_logger, log_event
from shared.schemas import DocumentInfo, DocumentListResponse, IngestResponse
from services.ingestion import pipeline

logger = get_logger("ingestion")
DEFAULT_EMBEDDING_URL = "http://embedding:8001"
DEFAULT_QDRANT_URL = "http://qdrant-1:6333"
EMBEDDING_URL = os.getenv("EMBEDDING_URL", DEFAULT_EMBEDDING_URL).rstrip("/")
QDRANT_URL = os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL).rstrip("/")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "policies_c512_o10")
INGESTION_CHUNK_SIZE = int(os.getenv("INGESTION_CHUNK_SIZE", "512"))
INGESTION_OVERLAP = int(os.getenv("INGESTION_OVERLAP", "51"))
WORKER_INDEX = int(os.getenv("WORKER_INDEX", "0"))
WORKER_COUNT = max(1, int(os.getenv("WORKER_COUNT", "1")))
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

documents_indexed_total = Counter(
    "documents_indexed_total",
    "Documents processed by ingestion status.",
    ("status",),
)
chunks_indexed_total = Counter(
    "chunks_indexed_total",
    "Chunks indexed into the vector store.",
)
ingestion_duration_seconds = Histogram(
    "ingestion_duration_seconds",
    "PDF ingestion duration in seconds.",
)
chunks_per_second = Gauge(
    "chunks_per_second",
    "Recent PDF chunk indexing throughput.",
)
embedding_latency_seconds = Histogram(
    "embedding_latency_seconds",
    "Embedding latency during ingestion.",
)
ingestion_errors_total = Counter(
    "ingestion_errors_total",
    "PDF ingestion errors.",
)


def owns_file_partition(
    pdf_path: Path,
    worker_index: int = WORKER_INDEX,
    worker_count: int = WORKER_COUNT,
) -> bool:
    if worker_count <= 1:
        return True
    partition_key = pdf_path.name.encode("utf-8")
    digest_int = int(hashlib.sha256(partition_key).hexdigest(), 16)
    return (digest_int % worker_count) == (worker_index % worker_count)


class FolderIngestRequest(BaseModel):
    pattern: str = "*.pdf"


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")


@asynccontextmanager
async def lifespan(application: FastAPI):
    tokenizer = load_tokenizer()
    qdrant = QdrantClient(url=QDRANT_URL, timeout=30)
    application.state.tokenizer = tokenizer
    application.state.qdrant = qdrant
    pipeline.configure_runtime(tokenizer, qdrant)
    try:
        try:
            qdrant.get_collection(QDRANT_COLLECTION)
        except UnexpectedResponse as exc:
            if exc.status_code != 404:
                raise
            logger.warning(
                "Qdrant collection '%s' is missing; create it with "
                "scripts/init_qdrant.py",
                QDRANT_COLLECTION,
            )
        yield
    finally:
        pipeline.configure_runtime(None, None)
        await asyncio.to_thread(qdrant.close)


app = FastAPI(title="InsureMind Ingestion Service", lifespan=lifespan)


def _begin_request(request: Request) -> tuple[str, float]:
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    return request_id, time.perf_counter()


def _log_request(request_id: str, event: str, started_at: float) -> None:
    log_event(
        logger,
        "info",
        "handled ingestion request",
        request_id=request_id,
        event=event,
        duration_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )


def _internal_error_response(request_id: str, event: str, exc: Exception) -> JSONResponse:
    logger.exception(
        f"{event} endpoint failed",
        extra={
            "request_id": request_id,
            "extra_fields": {"error": str(exc)},
        },
    )
    return JSONResponse(
        status_code=500,
        content={
            "error_code": "internal_error",
            "message": "internal server error",
        },
    )


@app.get("/health", response_model=None)
def health(request: Request) -> dict[str, str] | JSONResponse:
    request_id, started_at = _begin_request(request)
    try:
        return {
            "status": "ok",
            "service": "ingestion",
            "worker_index": str(WORKER_INDEX),
            "worker_count": str(WORKER_COUNT),
        }
    except Exception as exc:
        return _internal_error_response(request_id, "health", exc)
    finally:
        _log_request(request_id, "health", started_at)


@app.get("/metrics", response_model=None)
def metrics(request: Request) -> Response | JSONResponse:
    request_id, started_at = _begin_request(request)
    try:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
    except Exception as exc:
        return _internal_error_response(request_id, "metrics", exc)
    finally:
        _log_request(request_id, "metrics", started_at)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
) -> IngestResponse | JSONResponse:
    request_id, started_at = _begin_request(request)
    try:
        response.headers["X-Request-ID"] = request_id
        filename = Path((file.filename or "").replace("\\", "/")).name
        if Path(filename).suffix.lower() != ".pdf":
            documents_indexed_total.labels(status="failed").inc()
            ingestion_errors_total.inc()
            return JSONResponse(
                status_code=400,
                content={
                    "error_code": "invalid_extension",
                    "message": "only .pdf allowed",
                },
            )

        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"error_code": "file_too_large"},
            )
        if not contents.startswith(b"%PDF"):
            documents_indexed_total.labels(status="failed").inc()
            ingestion_errors_total.inc()
            return JSONResponse(
                status_code=400,
                content={"error_code": "invalid_pdf"},
            )

        raw_directory = Path("data") / "raw"
        target_path = raw_directory / filename
        raw_directory.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(contents)
        result = await pipeline.ingest_single_pdf(
            target_path,
            EMBEDDING_URL,
            QDRANT_URL,
            QDRANT_COLLECTION,
            INGESTION_CHUNK_SIZE,
            INGESTION_OVERLAP,
            request_id,
        )

        if result["status"] == "failed":
            documents_indexed_total.labels(status="failed").inc()
            ingestion_errors_total.inc()
            response.status_code = 400
        else:
            documents_indexed_total.labels(status=result["status"]).inc()
            chunk_count = int(result.get("chunks", 0) or 0)
            chunks_indexed_total.inc(chunk_count)
            elapsed_seconds = max(time.perf_counter() - started_at, 0.001)
            ingestion_duration_seconds.observe(elapsed_seconds)
            chunks_per_second.set(chunk_count / elapsed_seconds)
        return IngestResponse(
            status=result["status"],
            doc_id=result.get("doc_id"),
            doc_name=result.get("doc_name"),
            chunks=result.get("chunks", 0),
            error=result.get("error"),
            request_id=request_id,
        )
    except Exception as exc:
        return _internal_error_response(request_id, "ingest", exc)
    finally:
        _log_request(request_id, "ingest", started_at)
        try:
            await file.close()
        except Exception as exc:
            logger.exception(
                "Failed to close uploaded file",
                extra={
                    "request_id": request_id,
                    "extra_fields": {"error": str(exc)},
                },
            )


@app.post("/ingest/folder")
async def ingest_folder(
    request: Request,
    body: FolderIngestRequest | None = Body(default=None),
) -> JSONResponse:
    request_id, started_at = _begin_request(request)
    try:
        folder = Path(os.getenv("INGESTION_FOLDER", "data/raw"))
        pattern = body.pattern if body is not None else "*.pdf"
        results: dict[str, list[dict]] = {
            "indexed": [],
            "duplicates": [],
            "skipped": [],
            "failed": [],
        }
        files = sorted(path for path in folder.glob(pattern) if path.is_file())

        for pdf_path in files:
            if not owns_file_partition(pdf_path, WORKER_INDEX, WORKER_COUNT):
                results["skipped"].append(
                    {
                        "status": "skipped",
                        "doc_name": pdf_path.name,
                        "worker_index": WORKER_INDEX,
                        "worker_count": WORKER_COUNT,
                    }
                )
                continue

            file_started_at = time.perf_counter()
            status = "failed"
            try:
                result = await pipeline.ingest_single_pdf(
                    pdf_path,
                    EMBEDDING_URL,
                    QDRANT_URL,
                    QDRANT_COLLECTION,
                    INGESTION_CHUNK_SIZE,
                    INGESTION_OVERLAP,
                    request_id,
                )
                if not isinstance(result, dict):
                    raise TypeError("ingest_single_pdf returned a non-dictionary result")

                file_result = dict(result)
                file_result.setdefault("doc_name", pdf_path.name)
                status = file_result.get("status", "")
                if status in {"indexed", "duplicate", "failed"}:
                    bucket = "duplicates" if status == "duplicate" else status
                    results[bucket].append(file_result)
                else:
                    raise ValueError(f"Unexpected ingestion status: {status!r}")
            except Exception as exc:
                logger.exception(
                    "Folder PDF ingestion failed",
                    extra={
                        "request_id": request_id,
                        "extra_fields": {
                            "filename": pdf_path.name,
                            "error": str(exc),
                        },
                    },
                )
                status = "failed"
                results["failed"].append(
                    {
                        "status": status,
                        "doc_name": pdf_path.name,
                        "error": str(exc),
                    }
                )
            finally:
                log_event(
                    logger,
                    "info",
                    "completed folder PDF ingestion",
                    request_id=request_id,
                    event="folder_file_completed",
                    filename=pdf_path.name,
                    outcome=status,
                    worker_index=WORKER_INDEX,
                    worker_count=WORKER_COUNT,
                    duration_ms=round(
                        (time.perf_counter() - file_started_at) * 1000,
                        2,
                    ),
                )
        return JSONResponse(content=results)
    except Exception as exc:
        return _internal_error_response(request_id, "ingest_folder", exc)
    finally:
        _log_request(request_id, "ingest_folder", started_at)


@app.get("/documents", response_model=DocumentListResponse)
async def documents(request: Request) -> DocumentListResponse | JSONResponse:
    request_id, started_at = _begin_request(request)
    try:
        points, _ = await asyncio.to_thread(
            request.app.state.qdrant.scroll,
            collection_name=QDRANT_COLLECTION,
            limit=10_000,
            with_payload=["doc_id", "doc_name", "page", "ingested_at"],
        )
        grouped: dict[str, dict[str, str | int]] = {}
        for point in points:
            payload = getattr(point, "payload", None) or {}
            doc_id = payload.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id:
                continue

            doc_name = payload.get("doc_name")
            ingested_at = payload.get("ingested_at")
            if not isinstance(doc_name, str) or not isinstance(ingested_at, str):
                raise ValueError(
                    f"Qdrant payload for document {doc_id} is missing document metadata"
                )
            try:
                page_num = int(payload["page"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Qdrant payload for document {doc_id} has an invalid page"
                ) from exc

            document = grouped.setdefault(
                doc_id,
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page_count": 0,
                    "chunk_count": 0,
                    "ingested_at": ingested_at,
                },
            )
            document["page_count"] = max(int(document["page_count"]), page_num)
            document["chunk_count"] = int(document["chunk_count"]) + 1

        return DocumentListResponse(
            documents=[
                DocumentInfo(**document)
                for document in grouped.values()
            ]
        )
    except Exception as exc:
        return _internal_error_response(request_id, "documents", exc)
    finally:
        _log_request(request_id, "documents", started_at)