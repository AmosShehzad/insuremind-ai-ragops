from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Response
import httpx
from qdrant_client import QdrantClient
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from shared.logging_utils import get_logger, log_event
from shared.metrics import (
    errors_total,
    http_request_duration_seconds,
    http_requests_total,
    stage_latency_seconds,
)
from shared.schemas import (
    ChunkMetadata,
    HealthResponse,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)

SERVICE_NAME = "retrieval"
DEFAULT_QDRANT_URL = "http://qdrant-1:6333"
DEFAULT_COLLECTION = "policies_c512_o10"
DEFAULT_EMBEDDING_URL = "http://embedding:8001"
EXPECTED_DIM = int(os.getenv("EMBEDDING_DIM", os.getenv("EMBEDDING_DIMENSION", "384")))

logger = get_logger(SERVICE_NAME)
app = FastAPI(title="InsureMind Retrieval Service")


class RetrievePayload(RetrievalRequest):
    vector: list[float] | None = None


def resolve_qdrant_url() -> str:
    explicit_url = os.getenv("QDRANT_URL", "").strip()
    if explicit_url:
        return explicit_url.rstrip("/")

    host = os.getenv("QDRANT_HOST", "").strip()
    port = (
        os.getenv("QDRANT_HTTP_PORT")
        or os.getenv("QDRANT_PORT")
        or "6333"
    ).strip()
    if host:
        return f"http://{host}:{port}"

    return DEFAULT_QDRANT_URL


def get_qdrant_client() -> QdrantClient:
    timeout_s = float(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))
    return QdrantClient(url=resolve_qdrant_url(), timeout=timeout_s)


def embed_query_text(query: str, request_id: str) -> list[float]:
    embedding_url = os.getenv("EMBEDDING_URL", DEFAULT_EMBEDDING_URL).rstrip("/")
    timeout_s = float(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))
    try:
        with httpx.Client(timeout=timeout_s) as http_client:
            resp = http_client.post(
                f"{embedding_url}/embed",
                json={"texts": [query], "kind": "query", "request_id": request_id},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate query embedding: {exc}",
        ) from exc

    embeddings = data.get("embeddings") or []
    if not embeddings or not isinstance(embeddings[0], list):
        raise HTTPException(
            status_code=502,
            detail="Embedding service returned no valid vector",
        )
    return [float(x) for x in embeddings[0]]


def point_to_chunk(point: Any, index: int) -> RetrievedChunk | None:
    raw_payload: dict[str, Any] = dict(getattr(point, "payload", None) or {})
    point_id = str(getattr(point, "id", f"point-{index}"))

    text_val = (
        raw_payload.get("text")
        or raw_payload.get("content")
        or raw_payload.get("chunk_text")
        or ""
    )
    if not isinstance(text_val, str) or not text_val.strip():
        return None

    chunk_id = str(raw_payload.get("chunk_id") or point_id)
    document_id = str(
        raw_payload.get("document_id")
        or raw_payload.get("doc_id")
        or raw_payload.get("source_file")
        or "unknown-document"
    )
    source_file = raw_payload.get("source_file") or raw_payload.get("filename")
    page_raw = raw_payload.get("page") if raw_payload.get("page") is not None else raw_payload.get("page_number")
    page: int | None = None
    if page_raw is not None:
        try:
            page_int = int(page_raw)
            if page_int >= 1:
                page = page_int
        except (TypeError, ValueError):
            page = None

    section = raw_payload.get("section") or raw_payload.get("heading")
    score = float(getattr(point, "score", 0.0) or 0.0)

    metadata = ChunkMetadata(
        document_id=document_id,
        source_file=str(source_file) if source_file else None,
        page=page,
        section=str(section) if section else None,
        chunk_id=chunk_id,
    )
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text_val.strip(),
        score=score,
        metadata=metadata,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/retrieve", response_model=RetrievalResponse)
def retrieve(payload: RetrievePayload, response: Response) -> RetrievalResponse:
    start = time.perf_counter()
    request_id = payload.request_id or str(uuid.uuid4())
    collection_name = os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)

    if payload.vector is not None:
        query_vector = [float(x) for x in payload.vector]
    else:
        query_vector = embed_query_text(payload.query, request_id=request_id)

    if len(query_vector) != EXPECTED_DIM:
        raise HTTPException(
            status_code=422,
            detail=f"Expected vector dimension {EXPECTED_DIM}, got {len(query_vector)}",
        )

    try:
        client = get_qdrant_client()
        query_result = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=payload.top_k,
            with_payload=True,
        )
        points = list(getattr(query_result, "points", None) or [])
    except HTTPException:
        raise
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        elapsed_seconds = elapsed_ms / 1000
        stage_latency_seconds.labels(stage="retrieve").observe(elapsed_seconds)
        http_request_duration_seconds.labels(
            service=SERVICE_NAME, method="POST", endpoint="/retrieve"
        ).observe(elapsed_seconds)
        http_requests_total.labels(
            service=SERVICE_NAME, method="POST", endpoint="/retrieve", status="502"
        ).inc()
        errors_total.labels(
            service=SERVICE_NAME, stage="retrieve", error="qdrant"
        ).inc()
        log_event(
            logger,
            "error",
            "qdrant retrieval failed",
            request_id=request_id,
            collection=collection_name,
            top_k=payload.top_k,
            latency_ms=elapsed_ms,
            error=str(exc),
        )
        raise HTTPException(
            status_code=502,
            detail=f"Qdrant query failed on collection '{collection_name}': {exc}",
        ) from exc

    chunks = [
        chunk
        for idx, pt in enumerate(points)
        if (chunk := point_to_chunk(pt, idx)) is not None
    ]
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    elapsed_seconds = elapsed_ms / 1000
    stage_latency_seconds.labels(stage="retrieve").observe(elapsed_seconds)
    http_request_duration_seconds.labels(
        service=SERVICE_NAME, method="POST", endpoint="/retrieve"
    ).observe(elapsed_seconds)
    http_requests_total.labels(
        service=SERVICE_NAME, method="POST", endpoint="/retrieve", status="200"
    ).inc()

    response.headers["X-Retrieval-Count"] = str(len(chunks))
    response.headers["X-Top-K"] = str(payload.top_k)

    log_event(
        logger,
        "info",
        "retrieved chunks from qdrant",
        request_id=request_id,
        collection=collection_name,
        top_k=payload.top_k,
        returned_count=len(chunks),
        latency_ms=elapsed_ms,
    )

    return RetrievalResponse(
        query=payload.query,
        chunks=chunks,
        latency_ms=elapsed_ms,
    )
