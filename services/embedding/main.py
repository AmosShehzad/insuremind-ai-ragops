from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastembed import TextEmbedding
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from shared.metrics import (
    http_request_duration_seconds,
    http_requests_total,
    stage_latency_seconds,
)

from shared.logging_utils import get_logger, log_event


MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
MAX_TEXTS = 64
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

logger = get_logger("embedding")
embedding_requests_total = Counter(
    "embedding_requests_total",
    "Embedding requests by kind.",
    labelnames=("kind",),
)
embedding_latency_seconds = Histogram(
    "embedding_latency_seconds",
    "Embedding request latency in seconds by kind.",
    labelnames=("kind",),
)
embedding_texts_total = Counter(
    "embedding_texts_total",
    "Number of texts embedded by kind.",
    labelnames=("kind",),
)


class EmbedRequest(BaseModel):
    texts: list[str]
    kind: str
    request_id: str | None = None


@asynccontextmanager
async def lifespan(application: FastAPI):
    warmup_started = time.perf_counter()
    model = TextEmbedding(model_name=MODEL_NAME)
    await asyncio.to_thread(lambda: list(model.embed(["InsureMind embedding warmup."])))
    log_event(
        logger,
        "info",
        "warmed embedding model",
        event="model_warmup_completed",
        warmup_duration_ms=round((time.perf_counter() - warmup_started) * 1000, 2),
    )
    application.state.model = model
    yield


app = FastAPI(title="InsureMind Embedding Service", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model": MODEL_NAME, "dim": EMBEDDING_DIM}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/embed")
def embed(payload: EmbedRequest) -> dict[str, Any]:
    start = time.perf_counter()
    request_id = payload.request_id or str(uuid.uuid4())
    kind = payload.kind
    num_texts = len(payload.texts)
    valid_kind = kind in {"query", "passage"}

    if valid_kind:
        embedding_requests_total.labels(kind=kind).inc()

    try:
        if not payload.texts:
            raise HTTPException(status_code=422, detail="empty_texts")
        if num_texts > MAX_TEXTS:
            raise HTTPException(status_code=422, detail="too_many_texts")
        if not valid_kind:
            raise HTTPException(status_code=422, detail="invalid_kind")

        model_texts = (
            [f"{QUERY_PREFIX}{text}" for text in payload.texts]
            if kind == "query"
            else payload.texts
        )
        vectors = [vector.tolist() for vector in app.state.model.embed(model_texts)]
        embedding_texts_total.labels(kind=kind).inc(num_texts)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        elapsed_seconds = latency_ms / 1000
        stage_latency_seconds.labels(stage="embed").observe(elapsed_seconds)
        http_request_duration_seconds.labels(
            service="embedding", method="POST", endpoint="/embed"
        ).observe(elapsed_seconds)
        http_requests_total.labels(
            service="embedding", method="POST", endpoint="/embed", status="200"
        ).inc()
        return {
            "embeddings": vectors,
            "model": MODEL_NAME,
            "dim": EMBEDDING_DIM,
            "latency_ms": latency_ms,
        }
    finally:
        elapsed_seconds = time.perf_counter() - start
        if valid_kind:
            embedding_latency_seconds.labels(kind=kind).observe(elapsed_seconds)
        log_event(
            logger,
            "info",
            "handled embedding request",
            request_id=request_id,
            kind=kind,
            num_texts=num_texts,
            latency_ms=round(elapsed_seconds * 1000, 2),
        )
