import time
from fastapi import FastAPI
from shared.logging_utils import get_logger, log_event
from shared.schemas import (
    ChunkMetadata,
    HealthResponse,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
)

SERVICE_NAME = "retrieval"
app = FastAPI(title="InsureMind Retrieval Service")
logger = get_logger(SERVICE_NAME)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.post("/retrieve", response_model=RetrievalResponse)
def retrieve(payload: RetrievalRequest) -> RetrievalResponse:
    start = time.perf_counter()
    fake_chunks = [
        RetrievedChunk(
            chunk_id="sample-chunk-001",
            text="Fake retrieved policy text covering standard policy terms and conditions.",
            score=0.85,
            metadata=ChunkMetadata(
                document_id="sample-policy-001",
                source_file="sample_motor_policy.pdf",
                page=1,
                section="General Coverage",
                chunk_id="sample-chunk-001",
            ),
        )
    ]
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    log_event(
        logger,
        "info",
        "returned fake retrieved chunks",
        request_id=payload.request_id,
        top_k=payload.top_k,
        latency_ms=elapsed_ms,
    )
    return RetrievalResponse(
        query=payload.query,
        chunks=fake_chunks[: payload.top_k],
        latency_ms=elapsed_ms,
    )
