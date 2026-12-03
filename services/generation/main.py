from __future__ import annotations

import os
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Response
import httpx
from pydantic import BaseModel, Field

from shared.logging_utils import get_logger, log_event
from shared.schemas import HealthResponse, LLMChatRequest, LLMChatResponse

SERVICE_NAME = "generation"
DEFAULT_MOCK_LLM_URL = "http://mock-llm:8005"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
INSUFFICIENT_CONTEXT_TOKEN = "INSUFFICIENT_CONTEXT"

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
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(chat_url, json=req_body)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail=f"Mock LLM timed out: {exc}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Mock LLM request failed: {exc}") from exc

    reply = str(data.get("reply") or "").strip()
    if not reply:
        raise HTTPException(status_code=502, detail="Mock LLM returned an empty reply")

    model_name = str(data.get("model") or "mock-llm")
    usage = extract_usage(data.get("usage"), built_messages, reply)
    return reply, model_name, usage


def call_groq(
    base_url: str,
    built_messages: list[dict[str, str]],
    timeout_s: float,
) -> tuple[str, str, TokenUsage]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is not set for Groq LLM_BASE_URL",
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

    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(chat_url, headers=headers, json=req_body)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail=f"Groq request timed out: {exc}") from exc
    except httpx.HTTPStatusError as exc:
        body_snippet = exc.response.text[:300] if exc.response is not None else str(exc)
        raise HTTPException(
            status_code=502,
            detail=f"Groq API error ({exc.response.status_code if exc.response else 'unknown'}): {body_snippet}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Groq request failed: {exc}") from exc

    choices = data.get("choices") or []
    message_obj = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
    reply = str(message_obj.get("content") or "").strip()
    if not reply:
        raise HTTPException(status_code=502, detail="Groq returned an empty message content")

    actual_model = str(data.get("model") or model_name)
    usage = extract_usage(data.get("usage"), built_messages, reply)
    return reply, actual_model, usage


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.post("/generate", response_model=GenerationResponse)
def generate(payload: LLMChatRequest, response: Response) -> GenerationResponse:
    start = time.perf_counter()
    request_id = payload.request_id or str(uuid.uuid4())
    base_url = resolve_llm_base_url()
    timeout_s = float(os.getenv("HTTP_TIMEOUT_SECONDS", os.getenv("LLM_TIMEOUT_SECONDS", "30")))
    built_messages = build_messages(payload)

    if is_groq_url(base_url):
        reply, model_name, usage = call_groq(
            base_url=base_url,
            built_messages=built_messages,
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
