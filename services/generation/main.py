from __future__ import annotations

import os
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Response
import httpx
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from shared.logging_utils import get_logger, log_event
from shared.metrics import (
    errors_total,
    http_request_duration_seconds,
    http_requests_total,
    llm_cost_usd_total,
    llm_tokens_total,
    stage_latency_seconds,
)
from shared.schemas import HealthResponse, LLMChatRequest, LLMChatResponse

SERVICE_NAME = "generation"
DEFAULT_MOCK_LLM_URL = "http://mock-llm:8005"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
INSUFFICIENT_CONTEXT_TOKEN = "INSUFFICIENT_CONTEXT"
RETRY_BACKOFFS_S = (0.5, 1.0)
MAX_RETRIES = 2

SYSTEM_PROMPT = """You are InsureMind AI, a strict insurance policy assistant.
Follow these rules strictly:
1. Answer ONLY using the provided policy context. Do not use outside knowledge or assumptions.
2. Cite every factual claim inline using the exact format [doc_name, p.X] (for example, [motor_policy.pdf, p.4]).
3. If the provided context does not contain enough information to answer the question reliably, output INSUFFICIENT_CONTEXT and nothing else."""

CITATION_PATTERN = re.compile(r"\[([^\[\],]+?),\s*p\.?\s*([^\[\]]+?)\]", re.IGNORECASE)

logger = get_logger(SERVICE_NAME)
app = FastAPI(title="InsureMind Generation Service")


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ParsedCitation(BaseModel):
    raw: str
    doc_name: str
    page: str


class GenerationResponse(LLMChatResponse):
    citations: list[ParsedCitation] = Field(default_factory=list)
    abstained: bool = False
    usage: TokenUsage = Field(default_factory=TokenUsage)


def _get_timeout_s() -> float:
    raw = os.getenv("HTTP_TIMEOUT_SECONDS", os.getenv("LLM_TIMEOUT_SECONDS", "30")).strip()
    try:
        return max(0.5, float(raw))
    except ValueError:
        return 30.0


def _post_with_bounded_retries_sync(
    url: str,
    headers: dict[str, str],
    json_body: dict[str, Any],
    timeout_s: float,
    request_id: str,
    target_name: str,
) -> dict[str, Any]:
    last_kind = "error"
    last_detail = f"{target_name} unavailable"

    for attempt in range(MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=httpx.Timeout(min(timeout_s, 1.5), connect=min(1.0, timeout_s)), limits=httpx.Limits(max_keepalive_connections=0, keepalive_expiry=0.0), headers={"Connection": "close"}) as client:
                resp = client.post(url, headers=headers, json=json_body)
            if resp.status_code == 429:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFFS_S[attempt])
                    continue
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "rate_limited",
                        "service": target_name,
                        "reason": "upstream returned HTTP 429",
                        "request_id": request_id,
                    },
                )
            if resp.status_code >= 500:
                last_kind = "5xx"
                last_detail = f"{target_name} returned HTTP {resp.status_code}"
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFFS_S[attempt])
                    continue
                raise HTTPException(
                    status_code=503,
                    detail={"error": "upstream_unavailable", "service": target_name, "reason": last_detail, "request_id": request_id},
                )
            resp.raise_for_status()
            return resp.json()
        except httpx.TimeoutException as exc:
            last_kind = "timeout"
            last_detail = f"{target_name} timed out"
            log_event(
                logger,
                "warning",
                "retrying upstream call after timeout",
                request_id=request_id,
                target=target_name,
                attempt=attempt + 1,
                max_retries=MAX_RETRIES,
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFFS_S[attempt])
                continue
            raise HTTPException(
                status_code=504,
                detail={"error": "upstream_timeout", "service": target_name, "reason": f"{last_detail}: {exc}", "request_id": request_id},
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else 502
            if status_code == 429:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFFS_S[attempt])
                    continue
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "rate_limited",
                        "service": target_name,
                        "reason": "upstream returned HTTP 429",
                        "request_id": request_id,
                    },
                ) from exc
            if status_code >= 500:
                last_kind = "5xx"
                last_detail = f"{target_name} returned HTTP {status_code}"
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFFS_S[attempt])
                    continue
                raise HTTPException(
                    status_code=503,
                    detail={"error": "upstream_unavailable", "service": target_name, "reason": last_detail, "request_id": request_id},
                ) from exc
            raise HTTPException(
                status_code=502,
                detail={"error": "bad_gateway", "service": target_name, "reason": f"{target_name} HTTP {status_code}", "request_id": request_id},
            ) from exc
        except httpx.HTTPError as exc:
            last_kind = "5xx"
            last_detail = f"{target_name} connection error"
            log_event(
                logger,
                "warning",
                "retrying upstream call after connection error",
                request_id=request_id,
                target=target_name,
                attempt=attempt + 1,
                max_retries=MAX_RETRIES,
            )
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFFS_S[attempt])
                continue
            raise HTTPException(
                status_code=503,
                detail={"error": "upstream_unavailable", "service": target_name, "reason": f"{last_detail}: {exc}", "request_id": request_id},
            ) from exc

    raise HTTPException(
        status_code=503 if last_kind == "5xx" else 504,
        detail={"error": "upstream_error", "service": target_name, "reason": last_detail, "request_id": request_id},
    )


def resolve_llm_base_url() -> str:
    raw = os.getenv("LLM_BASE_URL", "").strip()
    if raw:
        return raw.rstrip("/")
    mock_url = os.getenv("MOCK_LLM_URL", "").strip()
    if mock_url:
        return mock_url.rstrip("/")
    return DEFAULT_MOCK_LLM_URL


def is_groq_url(base_url: str) -> bool:
    return "groq.com" in base_url.lower()


def normalize_groq_chat_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/openai/v1"):
        return f"{cleaned}/chat/completions"
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/openai/v1/chat/completions"


def build_messages(payload: LLMChatRequest) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    has_system = False
    for msg in payload.messages:
        if msg.role == "system":
            if not has_system:
                messages[0] = {
                    "role": "system",
                    "content": f"{SYSTEM_PROMPT}\n\nAdditional instructions:\n{msg.content}",
                }
                has_system = True
            else:
                messages.append({"role": "system", "content": msg.content})
        else:
            messages.append({"role": msg.role, "content": msg.content})
    return messages


def parse_citations(text: str) -> list[ParsedCitation]:
    seen: set[tuple[str, str]] = set()
    citations: list[ParsedCitation] = []
    for match in CITATION_PATTERN.finditer(text):
        raw_match = match.group(0).strip()
        doc_name = match.group(1).strip()
        page_val = match.group(2).strip()
        key = (doc_name.lower(), page_val.lower())
        if key not in seen:
            seen.add(key)
            citations.append(
                ParsedCitation(
                    raw=raw_match,
                    doc_name=doc_name,
                    page=page_val,
                )
            )
    return citations


def extract_usage(raw_usage: Any, messages: list[dict[str, str]], reply_text: str) -> TokenUsage:
    if isinstance(raw_usage, dict):
        prompt_t = int(raw_usage.get("prompt_tokens") or 0)
        completion_t = int(raw_usage.get("completion_tokens") or 0)
        total_t = int(raw_usage.get("total_tokens") or (prompt_t + completion_t))
        return TokenUsage(
            prompt_tokens=max(0, prompt_t),
            completion_tokens=max(0, completion_t),
            total_tokens=max(0, total_t),
        )

    prompt_chars = sum(len(m.get("content", "")) for m in messages)
    est_prompt = max(1, prompt_chars // 4) if prompt_chars else 0
    est_completion = max(1, len(reply_text) // 4) if reply_text else 0
    return TokenUsage(
        prompt_tokens=est_prompt,
        completion_tokens=est_completion,
        total_tokens=est_prompt + est_completion,
    )


def call_mock_llm(
    base_url: str,
    payload: LLMChatRequest,
    built_messages: list[dict[str, str]],
    request_id: str,
    timeout_s: float,
) -> tuple[str, str, TokenUsage]:
    chat_url = base_url if base_url.endswith("/v1/chat") else f"{base_url}/v1/chat"
    req_body = {
        "messages": built_messages,
        "request_id": request_id,
    }
    data = _post_with_bounded_retries_sync(
        url=chat_url,
        headers={"Content-Type": "application/json"},
        json_body=req_body,
        timeout_s=timeout_s,
        request_id=request_id,
        target_name="mock-llm",
    )

    reply = str(data.get("reply") or "").strip()
    if not reply:
        raise HTTPException(
            status_code=502,
            detail={"error": "empty_upstream_reply", "service": "mock-llm", "request_id": request_id},
        )

    model_name = str(data.get("model") or "mock-llm")
    usage = extract_usage(data.get("usage"), built_messages, reply)
    return reply, model_name, usage


def call_groq(
    base_url: str,
    built_messages: list[dict[str, str]],
    request_id: str,
    timeout_s: float,
) -> tuple[str, str, TokenUsage]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail={"error": "missing_api_key", "service": "groq", "request_id": request_id},
        )

    model_name = (
        os.getenv("GROQ_MODEL")
        or os.getenv("LLM_MODEL")
        or DEFAULT_GROQ_MODEL
    ).strip()
    chat_url = normalize_groq_chat_url(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    req_body = {
        "model": model_name,
        "messages": built_messages,
        "temperature": 0.1,
    }

    data = _post_with_bounded_retries_sync(
        url=chat_url,
        headers=headers,
        json_body=req_body,
        timeout_s=timeout_s,
        request_id=request_id,
        target_name="groq",
    )

    choices = data.get("choices") or []
    message_obj = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
    reply = str(message_obj.get("content") or "").strip()
    if not reply:
        raise HTTPException(
            status_code=502,
            detail={"error": "empty_upstream_reply", "service": "groq", "request_id": request_id},
        )

    actual_model = str(data.get("model") or model_name)
    usage = extract_usage(data.get("usage"), built_messages, reply)
    return reply, actual_model, usage


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/generate", response_model=GenerationResponse)
def generate(payload: LLMChatRequest, response: Response) -> GenerationResponse:
    start = time.perf_counter()
    request_id = payload.request_id or str(uuid.uuid4())
    base_url = resolve_llm_base_url()
    timeout_s = _get_timeout_s()
    built_messages = build_messages(payload)

    if is_groq_url(base_url):
        reply, model_name, usage = call_groq(
            base_url=base_url,
            built_messages=built_messages,
            request_id=request_id,
            timeout_s=timeout_s,
        )
    else:
        reply, model_name, usage = call_mock_llm(
            base_url=base_url,
            payload=payload,
            built_messages=built_messages,
            request_id=request_id,
            timeout_s=timeout_s,
        )

    abstained = INSUFFICIENT_CONTEXT_TOKEN in reply.upper()
    if abstained:
        reply = INSUFFICIENT_CONTEXT_TOKEN

    citations = [] if abstained else parse_citations(reply)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    elapsed_seconds = elapsed_ms / 1000
    stage_latency_seconds.labels(stage="llm").observe(elapsed_seconds)
    http_request_duration_seconds.labels(
        service=SERVICE_NAME, method="POST", endpoint="/generate"
    ).observe(elapsed_seconds)
    http_requests_total.labels(
        service=SERVICE_NAME, method="POST", endpoint="/generate", status="200"
    ).inc()
    llm_tokens_total.labels(type="prompt").inc(usage.prompt_tokens)
    llm_tokens_total.labels(type="completion").inc(usage.completion_tokens)
    llm_tokens_total.labels(type="total").inc(usage.total_tokens)
    llm_cost_usd_total.inc(usage.total_tokens * 0.000001)

    response.headers["X-Prompt-Tokens"] = str(usage.prompt_tokens)
    response.headers["X-Completion-Tokens"] = str(usage.completion_tokens)
    response.headers["X-Total-Tokens"] = str(usage.total_tokens)
    response.headers["X-Citations-Count"] = str(len(citations))

    log_event(
        logger,
        "info",
        "generated response",
        request_id=request_id,
        model=model_name,
        llm_base_url=base_url,
        abstained=abstained,
        citations_count=len(citations),
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        latency_ms=elapsed_ms,
    )

    return GenerationResponse(
        reply=reply,
        model=model_name,
        latency_ms=elapsed_ms,
        citations=citations,
        abstained=abstained,
        usage=usage,
    )