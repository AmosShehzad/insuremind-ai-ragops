from __future__ import annotations

import asyncio
import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Response
import httpx
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from pydantic import BaseModel, Field

from shared.logging_utils import get_logger, log_event
from shared.metrics import (
    errors_total,
    http_request_duration_seconds,
    http_requests_total,
    stage_latency_seconds,
)
from shared.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
)

SERVICE_NAME = "gateway"
DEFAULT_EMBEDDING_URL = "http://embedding:8001"
DEFAULT_RETRIEVAL_URL = "http://retrieval:8002"
DEFAULT_GENERATION_URL = "http://generation:8003"
DEFAULT_TAU = 0.72
INSUFFICIENT_CONTEXT_TOKEN = "INSUFFICIENT_CONTEXT"
RETRY_BACKOFFS_S = (0.5, 1.0)
MAX_RETRIES = 2

logger = get_logger(SERVICE_NAME)
app = FastAPI(title="InsureMind Gateway Service")

requests_rejected_total = Counter(
    "requests_rejected_total",
    "Total requests rejected by gateway backpressure.",
    ("service", "endpoint", "status_code", "reason"),
)


class StageTimings(BaseModel):
    embedding_latency_ms: float = Field(ge=0.0)
    retrieval_latency_ms: float = Field(ge=0.0)
    generation_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)


class GatewayQueryResponse(QueryResponse):
    embedding_latency_ms: float = Field(default=0.0, ge=0.0)
    sources: list[SourceCitation] = Field(default_factory=list)
    timings: StageTimings


def _get_url(env_name: str, fallback: str) -> str:
    val = os.getenv(env_name, "").strip()
    return (val or fallback).rstrip("/")


def _get_timeout_s() -> float:
    raw = os.getenv("HTTP_TIMEOUT_SECONDS", "30").strip()
    try:
        return max(0.5, float(raw))
    except ValueError:
        return 30.0


def _get_tau() -> float:
    raw = os.getenv("TAU", str(DEFAULT_TAU)).strip()
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_TAU


def _get_max_concurrency() -> int:
    raw = os.getenv("GATEWAY_MAX_CONCURRENCY", "16").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 16


def _get_max_queue() -> int:
    raw = os.getenv("GATEWAY_MAX_QUEUE", "16").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 16


def _get_queue_timeout_s() -> float:
    raw = os.getenv("GATEWAY_QUEUE_TIMEOUT_S", "0.05").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.05


def _get_reject_status() -> int:
    raw = os.getenv("GATEWAY_REJECT_STATUS", "429").strip()
    if raw in ("429", "503"):
        return int(raw)
    return 429


def _get_retry_after() -> str:
    raw = os.getenv("GATEWAY_RETRY_AFTER_S", "1").strip()
    try:
        return str(max(1, int(float(raw))))
    except ValueError:
        return "1"


_QUERY_SEMAPHORE: asyncio.Semaphore | None = None
_QUERY_SEMAPHORE_LIMIT: int | None = None
_ACTIVE_AND_QUEUED = 0


def _get_query_semaphore() -> asyncio.Semaphore:
    global _QUERY_SEMAPHORE, _QUERY_SEMAPHORE_LIMIT
    limit = _get_max_concurrency()
    if _QUERY_SEMAPHORE is None or _QUERY_SEMAPHORE_LIMIT != limit:
        _QUERY_SEMAPHORE = asyncio.Semaphore(limit)
        _QUERY_SEMAPHORE_LIMIT = limit
    return _QUERY_SEMAPHORE


async def _acquire_backpressure_slot(request_id: str) -> asyncio.Semaphore:
    global _ACTIVE_AND_QUEUED
    sem = _get_query_semaphore()
    max_pending = _get_max_concurrency() + _get_max_queue()
    reject_code = _get_reject_status()
    retry_after = _get_retry_after()
    queue_timeout = _get_queue_timeout_s()

    if _ACTIVE_AND_QUEUED >= max_pending:
        requests_rejected_total.labels(
            service=SERVICE_NAME,
            endpoint="/query",
            status_code=str(reject_code),
            reason="queue_full",
        ).inc()
        errors_total.labels(
            service=SERVICE_NAME,
            stage="backpressure",
            error="queue_full",
        ).inc()
        http_requests_total.labels(
            service=SERVICE_NAME,
            method="POST",
            endpoint="/query",
            status=str(reject_code),
        ).inc()
        log_event(
            logger,
            "warning",
            "rejected request due to full backpressure queue",
            request_id=request_id,
            status_code=reject_code,
            pending=_ACTIVE_AND_QUEUED,
            max_pending=max_pending,
        )
        raise HTTPException(
            status_code=reject_code,
            detail={
                "error": "backpressure_rejected",
                "reason": "queue_full",
                "request_id": request_id,
            },
            headers={"Retry-After": retry_after},
        )

    _ACTIVE_AND_QUEUED += 1
    try:
        await asyncio.wait_for(sem.acquire(), timeout=queue_timeout)
        return sem
    except TimeoutError as exc:
        _ACTIVE_AND_QUEUED -= 1
        requests_rejected_total.labels(
            service=SERVICE_NAME,
            endpoint="/query",
            status_code=str(reject_code),
            reason="queue_timeout",
        ).inc()
        errors_total.labels(
            service=SERVICE_NAME,
            stage="backpressure",
            error="queue_timeout",
        ).inc()
        http_requests_total.labels(
            service=SERVICE_NAME,
            method="POST",
            endpoint="/query",
            status=str(reject_code),
        ).inc()
        log_event(
            logger,
            "warning",
            "rejected request after short queue wait timeout",
            request_id=request_id,
            status_code=reject_code,
            queue_timeout_s=queue_timeout,
        )
        raise HTTPException(
            status_code=reject_code,
            detail={
                "error": "backpressure_rejected",
                "reason": "queue_timeout",
                "request_id": request_id,
            },
            headers={"Retry-After": retry_after},
        ) from exc


async def _post_json_with_retries(
    url: str,
    json_body: dict[str, Any],
    timeout_s: float,
    request_id: str,
    stage_name: str,
) -> dict[str, Any]:
    for attempt in range(MAX_RETRIES + 1):
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(min(timeout_s, 1.5), connect=min(1.0, timeout_s)),
                limits=httpx.Limits(max_keepalive_connections=0, keepalive_expiry=0.0),
                headers={"Connection": "close"},
            ) as client:
                resp = await client.post(url, json=json_body)
            if resp.status_code >= 500:
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(RETRY_BACKOFFS_S[attempt])
                    continue
                status_out = 503 if stage_name == "generation" else 502
                raise HTTPException(
                    status_code=status_out,
                    detail={
                        "error": "upstream_5xx",
                        "stage": stage_name,
                        "upstream_status": resp.status_code,
                        "request_id": request_id,
                    },
                )
            resp.raise_for_status()
            return resp.json()
        except httpx.TimeoutException as exc:
            log_event(
                logger,
                "warning",
                "retrying downstream call after timeout",
                request_id=request_id,
                stage=stage_name,
                attempt=attempt + 1,
                max_retries=MAX_RETRIES,
            )
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_BACKOFFS_S[attempt])
                continue
            raise HTTPException(
                status_code=503 if stage_name == "generation" else 504,
                detail={
                    "error": "upstream_timeout",
                    "stage": stage_name,
                    "reason": str(exc),
                    "request_id": request_id,
                },
            ) from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code if exc.response is not None else 502
            if code >= 500:
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(RETRY_BACKOFFS_S[attempt])
                    continue
                status_out = 503 if stage_name == "generation" else 502
                raise HTTPException(
                    status_code=status_out,
                    detail={
                        "error": "upstream_5xx",
                        "stage": stage_name,
                        "upstream_status": code,
                        "request_id": request_id,
                    },
                ) from exc
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "upstream_http_error",
                    "stage": stage_name,
                    "upstream_status": code,
                    "request_id": request_id,
                },
            ) from exc
        except httpx.HTTPError as exc:
            log_event(
                logger,
                "warning",
                "retrying downstream call after transport error",
                request_id=request_id,
                stage=stage_name,
                attempt=attempt + 1,
                max_retries=MAX_RETRIES,
            )
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_BACKOFFS_S[attempt])
                continue
            status_out = 503 if stage_name == "generation" else 502
            raise HTTPException(
                status_code=status_out,
                detail={
                    "error": "upstream_unavailable",
                    "stage": stage_name,
                    "reason": str(exc),
                    "request_id": request_id,
                },
            ) from exc

    raise HTTPException(
        status_code=503,
        detail={"error": "upstream_unavailable", "stage": stage_name, "request_id": request_id},
    )


def _format_context_and_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return f"Context:\n[No policy context retrieved]\n\nQuestion:\n{question}"

    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata") or {}
        source_file = (
            meta.get("source_file")
            or meta.get("document_id")
            or f"chunk_{idx}"
        )
        page_val = meta.get("page")
        page_label = f"p.{page_val}" if page_val is not None else "p.?"
        text = str(chunk.get("text") or "").strip()
        if text:
            formatted_blocks.append(f"[{source_file}, {page_label}] {text}")

    context_str = "\n\n".join(formatted_blocks) if formatted_blocks else "[No policy context text available]"
    return f"Context:\n{context_str}\n\nQuestion:\n{question}"


def _chunks_to_citations(chunks: list[dict[str, Any]]) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    for idx, chunk in enumerate(chunks):
        meta = chunk.get("metadata") or {}
        doc_id = str(
            meta.get("document_id")
            or meta.get("source_file")
            or f"doc-{idx + 1}"
        )
        source_file = meta.get("source_file")
        page_raw = meta.get("page")
        page_int: int | None = None
        if page_raw is not None:
            try:
                parsed = int(page_raw)
                if parsed >= 1:
                    page_int = parsed
            except (TypeError, ValueError):
                page_int = None

        section = meta.get("section")
        chunk_id = str(chunk.get("chunk_id") or meta.get("chunk_id") or f"chunk-{idx + 1}")
        citations.append(
            SourceCitation(
                document_id=doc_id,
                source_file=str(source_file) if source_file else None,
                page=page_int,
                section=str(section) if section else None,
                chunk_id=chunk_id,
            )
        )
    return citations


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=GatewayQueryResponse)
async def query(payload: QueryRequest, response: Response) -> GatewayQueryResponse:
    global _ACTIVE_AND_QUEUED
    req_id = payload.request_id or str(uuid.uuid4())
    sem = await _acquire_backpressure_slot(req_id)

    try:
        total_start = time.perf_counter()
        timeout_s = _get_timeout_s()

        embedding_url = _get_url("EMBEDDING_URL", DEFAULT_EMBEDDING_URL)
        retrieval_url = _get_url("RETRIEVAL_URL", DEFAULT_RETRIEVAL_URL)
        generation_url = _get_url("GENERATION_URL", DEFAULT_GENERATION_URL)

        # 1. Embedding stage
        emb_start = time.perf_counter()
        emb_data = await _post_json_with_retries(
            url=f"{embedding_url}/embed",
            json_body={"texts": [payload.question], "kind": "query", "request_id": req_id},
            timeout_s=timeout_s,
            request_id=req_id,
            stage_name="embedding",
        )
        embedding_latency_ms = round((time.perf_counter() - emb_start) * 1000, 2)
        stage_latency_seconds.labels(stage="embed").observe(embedding_latency_ms / 1000)

        vectors = emb_data.get("embeddings") or []
        if not vectors or not isinstance(vectors[0], list):
            raise HTTPException(
                status_code=502,
                detail={"error": "invalid_embedding_response", "stage": "embedding", "request_id": req_id},
            )
        query_vector = [float(x) for x in vectors[0]]

        # 2. Retrieval stage
        ret_start = time.perf_counter()
        ret_data = await _post_json_with_retries(
            url=f"{retrieval_url}/retrieve",
            json_body={
                "query": payload.question,
                "top_k": payload.top_k,
                "vector": query_vector,
                "request_id": req_id,
            },
            timeout_s=timeout_s,
            request_id=req_id,
            stage_name="retrieval",
        )
        retrieval_latency_ms = round((time.perf_counter() - ret_start) * 1000, 2)
        stage_latency_seconds.labels(stage="retrieve").observe(retrieval_latency_ms / 1000)

        chunks = list(ret_data.get("chunks") or [])
        tau = _get_tau()
        scores = [float(c.get("score") or 0.0) for c in chunks]
        max_score = max(scores) if scores else 0.0
        below_tau = (len(chunks) == 0) or (max_score < tau)

        if below_tau:
            generation_latency_ms = 0.0
            answer = INSUFFICIENT_CONTEXT_TOKEN
            citations = []
            abstained = True
        else:
            citations = _chunks_to_citations(chunks)
            prompt_content = _format_context_and_prompt(payload.question, chunks)

            # 3. Generation stage
            gen_start = time.perf_counter()
            gen_data = await _post_json_with_retries(
                url=f"{generation_url}/generate",
                json_body={
                    "messages": [{"role": "user", "content": prompt_content}],
                    "request_id": req_id,
                },
                timeout_s=timeout_s,
                request_id=req_id,
                stage_name="generation",
            )
            generation_latency_ms = round((time.perf_counter() - gen_start) * 1000, 2)
            stage_latency_seconds.labels(stage="llm").observe(generation_latency_ms / 1000)

            answer = str(gen_data.get("reply") or "").strip()
            abstained = bool(gen_data.get("abstained")) or (INSUFFICIENT_CONTEXT_TOKEN in answer.upper())
            if abstained:
                answer = INSUFFICIENT_CONTEXT_TOKEN
                citations = []

        total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
        http_request_duration_seconds.labels(
            service=SERVICE_NAME,
            method="POST",
            endpoint="/query",
        ).observe(total_latency_ms / 1000)
        http_requests_total.labels(
            service=SERVICE_NAME,
            method="POST",
            endpoint="/query",
            status="200",
        ).inc()

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Embedding-Latency-Ms"] = str(embedding_latency_ms)
        response.headers["X-Retrieval-Latency-Ms"] = str(retrieval_latency_ms)
        response.headers["X-Generation-Latency-Ms"] = str(generation_latency_ms)
        response.headers["X-Total-Latency-Ms"] = str(total_latency_ms)

        log_event(
            logger,
            "info",
            "completed gateway query orchestration",
            request_id=req_id,
            top_k=payload.top_k,
            chunks_count=len(chunks),
            citations_count=len(citations),
            abstained=abstained,
            embedding_latency_ms=embedding_latency_ms,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=total_latency_ms,
        )

        return GatewayQueryResponse(
            question=payload.question,
            answer=answer,
            citations=citations,
            sources=citations,
            abstained=abstained,
            request_id=req_id,
            total_latency_ms=total_latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            timings=StageTimings(
                embedding_latency_ms=embedding_latency_ms,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=generation_latency_ms,
                total_latency_ms=total_latency_ms,
            ),
        )
    finally:
        sem.release()
        _ACTIVE_AND_QUEUED = max(0, _ACTIVE_AND_QUEUED - 1)
