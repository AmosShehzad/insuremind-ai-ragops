import os
import random
import time
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from shared.logging_utils import get_logger, log_event
from shared.schemas import HealthResponse, LLMChatRequest, LLMChatResponse

SERVICE_NAME = "mock-llm"
app = FastAPI(title="InsureMind Mock LLM Service")
logger = get_logger(SERVICE_NAME)
mock_requests_total = Counter(
    "mock_llm_requests_total",
    "Mock LLM requests by outcome.",
    ("outcome",),
)


def _get_delay_ms() -> float:
    raw = os.getenv("MOCK_DELAY_MS", "0")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0


def _get_error_rate() -> float:
    raw = os.getenv("MOCK_ERROR_RATE", "0")
    try:
        return min(1.0, max(0.0, float(raw)))
    except ValueError:
        return 0.0


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat", response_model=LLMChatResponse)
def chat(payload: LLMChatRequest) -> LLMChatResponse:
    start = time.perf_counter()
    delay_ms = _get_delay_ms()
    error_rate = _get_error_rate()

    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)

    if error_rate > 0 and random.random() < error_rate:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        mock_requests_total.labels(outcome="error").inc()
        log_event(
            logger,
            "error",
            "simulated mock llm error",
            request_id=payload.request_id,
            error_rate=error_rate,
            latency_ms=elapsed_ms,
        )
        raise HTTPException(status_code=500, detail="Simulated Mock LLM error")

    last_user_msg = next(
        (m.content for m in reversed(payload.messages) if m.role == "user"),
        "",
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    mock_requests_total.labels(outcome="success").inc()
    log_event(
        logger,
        "info",
        "completed mock llm chat",
        request_id=payload.request_id,
        delay_ms=delay_ms,
        latency_ms=elapsed_ms,
    )
    return LLMChatResponse(
        reply=f"[MOCK LLM] Response for: {last_user_msg}",
        model="mock-llm",
        latency_ms=elapsed_ms,
    )
