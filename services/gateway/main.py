from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Response
import httpx
from pydantic import BaseModel, Field

from shared.logging_utils import get_logger, log_event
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
INSUFFICIENT_CONTEXT_TOKEN = "INSUFFICIENT_CONTEXT"

logger = get_logger(SERVICE_NAME)
app = FastAPI(title="InsureMind Gateway Service")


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
        return max(1.0, float(raw))
    except ValueError:
        return 30.0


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


@app.post("/query", response_model=GatewayQueryResponse)
async def query(payload: QueryRequest, response: Response) -> GatewayQueryResponse:
    total_start = time.perf_counter()
    req_id = payload.request_id or str(uuid.uuid4())
    timeout_s = _get_timeout_s()

    embedding_url = _get_url("EMBEDDING_URL", DEFAULT_EMBEDDING_URL)
    retrieval_url = _get_url("RETRIEVAL_URL", DEFAULT_RETRIEVAL_URL)
    generation_url = _get_url("GENERATION_URL", DEFAULT_GENERATION_URL)

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        # 1. Embedding stage
        emb_start = time.perf_counter()
        try:
            emb_resp = await client.post(
                f"{embedding_url}/embed",
                json={
                    "texts": [payload.question],
                    "kind": "query",
                    "request_id": req_id,
                },
            )
            emb_resp.raise_for_status()
            emb_data = emb_resp.json()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail=f"Embedding service timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Embedding service error: {exc}") from exc
        embedding_latency_ms = round((time.perf_counter() - emb_start) * 1000, 2)

        vectors = emb_data.get("embeddings") or []
        if not vectors or not isinstance(vectors[0], list):
            raise HTTPException(status_code=502, detail="Embedding service returned no vector")
        query_vector = [float(x) for x in vectors[0]]

        # 2. Retrieval stage
        ret_start = time.perf_counter()
        try:
            ret_resp = await client.post(
                f"{retrieval_url}/retrieve",
                json={
                    "query": payload.question,
                    "top_k": payload.top_k,
                    "vector": query_vector,
                    "request_id": req_id,
                },
            )
            ret_resp.raise_for_status()
            ret_data = ret_resp.json()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail=f"Retrieval service timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Retrieval service error: {exc}") from exc
        retrieval_latency_ms = round((time.perf_counter() - ret_start) * 1000, 2)

        chunks = list(ret_data.get("chunks") or [])
        citations = _chunks_to_citations(chunks)
        prompt_content = _format_context_and_prompt(payload.question, chunks)

        # 3. Generation stage
        gen_start = time.perf_counter()
        try:
            gen_resp = await client.post(
                f"{generation_url}/generate",
                json={
                    "messages": [{"role": "user", "content": prompt_content}],
                    "request_id": req_id,
                },
            )
            gen_resp.raise_for_status()
            gen_data = gen_resp.json()
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail=f"Generation service timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Generation service error: {exc}") from exc
        generation_latency_ms = round((time.perf_counter() - gen_start) * 1000, 2)

    answer = str(gen_data.get("reply") or "").strip()
    abstained = bool(gen_data.get("abstained")) or (INSUFFICIENT_CONTEXT_TOKEN in answer.upper())
    if abstained:
        answer = INSUFFICIENT_CONTEXT_TOKEN
        citations = []

    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)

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
