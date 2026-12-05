from __future__ import annotations

import asyncio
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid

import httpx
import pymupdf
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct

from shared.logging_utils import get_logger, log_event

DEFAULT_EMBED_BATCH = int(os.getenv("INGESTION_EMBED_BATCH", "32"))

logger = get_logger("ingestion")

_chunk_index: ContextVar[int] = ContextVar("ingestion_chunk_index", default=0)
_indexed_cache: dict[str, bool] = {}
_tokenizer: Any = None
_qdrant_client: QdrantClient | None = None


def configure_runtime(tokenizer: Any, qdrant_client: QdrantClient | None) -> None:
    global _tokenizer, _qdrant_client
    _tokenizer = tokenizer
    _qdrant_client = qdrant_client


def _get_qdrant_client(qdrant_url: str) -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(url=qdrant_url, timeout=30)
    return _qdrant_client


def _log_ingest_failure(request_id: str, doc_id: str | None, error: str) -> None:
    log_event(
        logger,
        "error",
        "PDF ingestion failed",
        request_id=request_id,
        doc_id=doc_id,
        error=error,
    )


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def parse_pdf(pdf_path: Path) -> list[dict]:
    pages: list[dict] = []
    with pymupdf.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            page_data = page.get_text("dict")
            lines: list[tuple[str, list[int]]] = []
            font_sizes: list[tuple[int, float]] = []

            for block in page_data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(str(span.get("text", "")) for span in spans).strip()
                    if not line_text:
                        continue
                    span_indices: list[int] = []
                    for span in spans:
                        size = float(span.get("size", 0.0))
                        if size > 0:
                            span_indices.append(len(font_sizes))
                            font_sizes.append((len(font_sizes), size))
                    lines.append((line_text, span_indices))

            large_font_spans: set[int] = set()
            if font_sizes:
                smallest_size = min(size for _, size in font_sizes)
                top_span_count = max(1, math.ceil(0.05 * len(font_sizes)))
                large_font_spans = {
                    span_index
                    for span_index, size in sorted(
                        font_sizes,
                        key=lambda item: item[1],
                        reverse=True,
                    )[:top_span_count]
                    if size > smallest_size
                }

            headings: list[str] = []
            for line_text, span_indices in lines:
                large_font = any(
                    span_index in large_font_spans for span_index in span_indices
                )
                all_caps_short = (
                    len(line_text) < 80
                    and any(character.isalpha() for character in line_text)
                    and line_text.isupper()
                )
                if large_font or all_caps_short:
                    headings.append(line_text)

            pages.append(
                {
                    "page_num": page_index + 1,
                    "text": page.get_text("text"),
                    "headings": headings,
                }
            )
    return pages


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text)

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if re.fullmatch(r"(?i)page\s+\d+\s+of\s+\d+", line) or re.fullmatch(r"\d+", line):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_page_by_tokens(
    text: str,
    page_num: int,
    headings: list[str],
    tokenizer,
    chunk_size: int = 512,
    overlap: int = 51,
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    if page_num == 1:
        _chunk_index.set(0)

    tokens = _token_ids(tokenizer, text)
    if not tokens:
        return []

    folded_text = text.casefold()
    heading_offsets: list[tuple[int, str]] = []
    search_from = 0
    for heading in headings:
        normalized_heading = heading.strip()
        if not normalized_heading:
            continue
        heading_position = folded_text.find(normalized_heading.casefold(), search_from)
        if heading_position < 0:
            heading_position = folded_text.find(normalized_heading.casefold())
        if heading_position < 0:
            continue
        token_position = len(_token_ids(tokenizer, text[:heading_position]))
        heading_offsets.append((token_position, normalized_heading))
        search_from = heading_position + len(normalized_heading)

    stride = chunk_size - overlap
    output: list[dict] = []
    next_chunk_index = _chunk_index.get()
    for start in range(0, len(tokens), stride):
        chunk_tokens = tokens[start : start + chunk_size]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        section = "untitled"
        for heading_position, heading in heading_offsets:
            if heading_position < start:
                section = heading
            else:
                break

        if chunk_text.strip():
            output.append(
                {
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_index": next_chunk_index,
                    "section": section,
                    "token_count": len(chunk_tokens),
                }
            )
            next_chunk_index += 1

        if start + chunk_size >= len(tokens):
            break

    _chunk_index.set(next_chunk_index)
    return output


def deterministic_point_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:{chunk_index}"))


async def embed_batch(texts: list[str], embedding_url: str, request_id: str) -> list[list[float]]:
    all_embeddings: list[list[float]] = []
    async with httpx.AsyncClient(timeout=30) as client:
        for start in range(0, len(texts), DEFAULT_EMBED_BATCH):
            batch = texts[start : start + DEFAULT_EMBED_BATCH]
            payload = {
                "texts": batch,
                "kind": "passage",
                "request_id": request_id,
            }
            for attempt in range(2):
                try:
                    response = await client.post(
                        f"{embedding_url.rstrip('/')}/embed",
                        json=payload,
                        timeout=30,
                    )
                    response.raise_for_status()
                    embeddings = response.json().get("embeddings")
                    if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                        raise ValueError("Embedding service returned an invalid embeddings list")
                    all_embeddings.extend(
                        [[float(value) for value in vector] for vector in embeddings]
                    )
                    break
                except httpx.TimeoutException:
                    if attempt == 1:
                        raise
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code < 500 or attempt == 1:
                        raise
    return all_embeddings


async def doc_already_indexed(doc_id: str, qdrant_url: str, collection: str) -> bool:
    if doc_id in _indexed_cache:
        return _indexed_cache[doc_id]

    client = _get_qdrant_client(qdrant_url)
    scroll_filter = Filter(
        must=[
            FieldCondition(
                key="doc_id",
                match=MatchValue(value=doc_id),
            )
        ]
    )
    points, _ = await asyncio.to_thread(
        client.scroll,
        collection_name=collection,
        scroll_filter=scroll_filter,
        limit=1,
        with_payload=False,
    )
    is_indexed = bool(points)
    _indexed_cache[doc_id] = is_indexed
    return is_indexed


async def upsert_chunks(
    chunks: list[dict],
    vectors: list[list[float]],
    doc_metadata: dict,
    qdrant_url: str,
    collection: str,
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("The number of chunks must match the number of vectors")

    client = _get_qdrant_client(qdrant_url)
    ingested_at = datetime.now(timezone.utc).isoformat()
    points: list[PointStruct] = []
    for chunk, vector in zip(chunks, vectors):
        payload = {
            "doc_id": doc_metadata["doc_id"],
            "doc_name": doc_metadata["doc_name"],
            "source_file": doc_metadata["doc_name"],
            "page": chunk["page"],
            "section": chunk["section"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "chunk_size": doc_metadata["chunk_size"],
            "overlap": doc_metadata["overlap"],
            "ingested_at": ingested_at,
        }
        points.append(
            PointStruct(
                id=deterministic_point_id(
                    doc_metadata["doc_id"],
                    chunk["chunk_index"],
                ),
                vector=vector,
                payload=payload,
            )
        )

    upserted_count = 0
    for start in range(0, len(points), 100):
        batch = points[start : start + 100]
        await asyncio.to_thread(
            client.upsert,
            collection_name=collection,
            points=batch,
            wait=True,
        )
        upserted_count += len(batch)

    if upserted_count:
        _indexed_cache[doc_metadata["doc_id"]] = True
    return upserted_count


async def ingest_single_pdf(
    pdf_path: Path,
    embedding_url: str,
    qdrant_url: str,
    collection: str,
    chunk_size: int,
    overlap: int,
    request_id: str,
) -> dict:
    doc_id: str | None = None
    chunk_token = _chunk_index.set(0)
    try:
        doc_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        if await doc_already_indexed(doc_id, qdrant_url, collection):
            return {"status": "duplicate", "doc_id": doc_id, "chunks": 0}

        parse_started_at = time.perf_counter()
        log_event(
            logger,
            "info",
            "started parsing PDF",
            request_id=request_id,
            event="parse_started",
            doc_id=doc_id,
        )
        pages = await asyncio.to_thread(parse_pdf, pdf_path)
        parse_duration_ms = round((time.perf_counter() - parse_started_at) * 1000, 2)

        chunk_started_at = time.perf_counter()
        chunks: list[dict] = []
        tokenizer = _tokenizer
        if tokenizer is None:
            raise RuntimeError("The ingestion tokenizer has not been configured")
        for page in pages:
            cleaned = clean_text(page["text"])
            chunks.extend(
                chunk_page_by_tokens(
                    cleaned,
                    page["page_num"],
                    page["headings"],
                    tokenizer,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )
        chunk_duration_ms = round((time.perf_counter() - chunk_started_at) * 1000, 2)
        log_event(
            logger,
            "info",
            "completed PDF parsing and chunking",
            request_id=request_id,
            event="parse_completed",
            doc_id=doc_id,
            page_count=len(pages),
            chunk_count=len(chunks),
            parse_duration_ms=parse_duration_ms,
            chunk_duration_ms=chunk_duration_ms,
        )

        embedding_started_at = time.perf_counter()
        log_event(
            logger,
            "info",
            "started embedding chunks",
            request_id=request_id,
            event="embedding_started",
            doc_id=doc_id,
            chunk_count=len(chunks),
        )
        vectors = await embed_batch(
            [chunk["text"] for chunk in chunks],
            embedding_url,
            request_id,
        )
        embedding_duration_ms = round(
            (time.perf_counter() - embedding_started_at) * 1000,
            2,
        )
        log_event(
            logger,
            "info",
            "completed chunk embeddings",
            request_id=request_id,
            event="embedding_completed",
            doc_id=doc_id,
            embedding_count=len(vectors),
            embedding_duration_ms=embedding_duration_ms,
        )

        upsert_started_at = time.perf_counter()
        log_event(
            logger,
            "info",
            "started upserting chunks",
            request_id=request_id,
            event="upsert_started",
            doc_id=doc_id,
            chunk_count=len(chunks),
        )
        upserted_count = await upsert_chunks(
            chunks,
            vectors,
            {
                "doc_id": doc_id,
                "doc_name": pdf_path.name,
                "chunk_size": chunk_size,
                "overlap": overlap,
            },
            qdrant_url,
            collection,
        )
        upsert_duration_ms = round(
            (time.perf_counter() - upsert_started_at) * 1000,
            2,
        )
        log_event(
            logger,
            "info",
            "completed chunk upsert",
            request_id=request_id,
            event="upsert_completed",
            doc_id=doc_id,
            upserted_count=upserted_count,
            upsert_duration_ms=upsert_duration_ms,
        )
        if not chunks:
            error = "no extractable text (likely scanned PDF; OCR not implemented)"
            log_event(
                logger,
                "warning",
                error,
                request_id=request_id,
                event="ingest_failed_scanned",
                doc_id=doc_id,
                doc_name=pdf_path.name,
            )
            return {
                "status": "failed",
                "doc_id": doc_id,
                "doc_name": pdf_path.name,
                "chunks": 0,
                "error": error,
            }
        return {
            "status": "indexed",
            "doc_id": doc_id,
            "doc_name": pdf_path.name,
            "chunks": upserted_count,
        }
    except FileNotFoundError:
        error = f"file not found: {pdf_path}"
        _log_ingest_failure(request_id, doc_id, error)
        return {"status": "failed", "doc_id": doc_id, "error": error}
    except pymupdf.FileDataError:
        error = "invalid or corrupt PDF"
        _log_ingest_failure(request_id, doc_id, error)
        return {"status": "failed", "doc_id": doc_id, "error": error}
    except httpx.TimeoutException:
        error = "embedding service timeout"
        _log_ingest_failure(request_id, doc_id, error)
        return {"status": "failed", "doc_id": doc_id, "error": error}
    except UnexpectedResponse as exc:
        detail = exc.content.decode("utf-8", errors="replace").strip()
        if not detail:
            detail = f"{exc.status_code} {exc.reason_phrase}".strip()
        error = f"qdrant rejected upsert: {detail}"
        _log_ingest_failure(request_id, doc_id, error)
        return {"status": "failed", "doc_id": doc_id, "error": error}
    except Exception as exc:
        error = f"internal error: {type(exc).__name__}: {exc}"
        logger.exception(
            "PDF ingestion failed",
            extra={
                "request_id": request_id,
                "extra_fields": {"doc_id": doc_id, "error": error},
            },
        )
        return {
            "status": "failed",
            "doc_id": doc_id,
            "error": error,
        }
    finally:
        _chunk_index.reset(chunk_token)
