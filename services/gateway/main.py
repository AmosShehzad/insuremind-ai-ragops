import time
import uuid
from fastapi import FastAPI
from shared.logging_utils import get_logger, log_event
from shared.schemas import HealthResponse, QueryRequest, QueryResponse, SourceCitation

SERVICE_NAME = "gateway"
app = FastAPI(title="InsureMind Gateway Service")
logger = get_logger(SERVICE_NAME)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME)


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    req_id = payload.request_id or str(uuid.uuid4())
    fake_answer = (
        f"[FAKE A3 RESPONSE] Sample insurance policy answer for: '{payload.query}'. "
        "Please refer to the cited policy section for full terms."
    )
    citations = [
        SourceCitation(
            document_id="sample-policy-001",
            source_file="sample_motor_policy.pdf",
            page=1,
            section="General Coverage",
            chunk_id="sample-chunk-001",
        )
    ]
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    log_event(
        logger,
        "info",
        "handled fake query",
        request_id=req_id,
        top_k=payload.top_k,
        latency_ms=elapsed_ms,
    )
    return QueryResponse(
        query=payload.query,
        answer=fake_answer,
        citations=citations,
        abstained=False,
        request_id=req_id,
        total_latency_ms=elapsed_ms,
        retrieval_latency_ms=1.0,
        generation_latency_ms=1.0,
    )
