import time
from fastapi import FastAPI
from shared.logging_utils import get_logger, log_event
from shared.schemas import HealthResponse, LLMChatRequest, LLMChatResponse

SERVICE_NAME = "generation"
app = FastAPI(title="InsureMind Generation Service")
logger = get_logger(SERVICE_NAME)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.post("/generate", response_model=LLMChatResponse)
def generate(payload: LLMChatRequest) -> LLMChatResponse:
    start = time.perf_counter()
    last_user_msg = next(
        (m.content for m in reversed(payload.messages) if m.role == "user"),
        "",
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    log_event(
        logger,
        "info",
        "returned fake generation reply",
        request_id=payload.request_id,
        latency_ms=elapsed_ms,
    )
    return LLMChatResponse(
        reply=f"[FAKE A3 GENERATION] Placeholder answer for: {last_user_msg}",
        model="fake-generator-a3",
        latency_ms=elapsed_ms,
    )
