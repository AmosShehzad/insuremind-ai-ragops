import json
from shared.logging_utils import get_logger, log_event
from shared.schemas import (
    ChatMessage,
    ChunkMetadata,
    EmbeddingRequest,
    EmbeddingResponse,
    HealthResponse,
    IngestionRequest,
    IngestionResponse,
    LLMChatRequest,
    LLMChatResponse,
    QueryRequest,
    QueryResponse,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedChunk,
    SourceCitation,
)


def test_all_schemas_build_valid_objects():
    health = HealthResponse(service="gateway")
    meta = ChunkMetadata(
        document_id="doc-motor-01",
        source_file="motor_policy.pdf",
        page=3,
        section="Coverage",
        chunk_id="chunk-001",
    )
    chunk = RetrievedChunk(
        chunk_id="chunk-001",
        text="Motor insurance covers accidental collision and fire.",
        score=0.91,
        metadata=meta,
    )
    citation = SourceCitation(
        document_id="doc-motor-01",
        source_file="motor_policy.pdf",
        page=3,
        section="Coverage",
        chunk_id="chunk-001",
    )
    emb_req = EmbeddingRequest(texts=["What risks are covered?"], request_id="req-1")
    emb_res = EmbeddingResponse(
        embeddings=[[0.1, 0.2, 0.3]],
        model="BAAI/bge-small-en-v1.5",
        dimension=3,
        latency_ms=8.4,
    )
    ret_req = RetrievalRequest(query="What risks are covered?", top_k=5, request_id="req-1")
    ret_res = RetrievalResponse(query="What risks are covered?", chunks=[chunk], latency_ms=14.2)
    msg = ChatMessage(role="user", content="Summarize motor coverage.")
    llm_req = LLMChatRequest(messages=[msg], request_id="req-1")
    llm_res = LLMChatResponse(reply="Motor policy covers collision.", model="mock-llm", latency_ms=25.0)
    q_req = QueryRequest(question="What risks are covered?", top_k=5, request_id="req-1")
    q_res = QueryResponse(
        question="What risks are covered?",
        answer="Motor policy covers collision.",
        citations=[citation],
        abstained=False,
        request_id="req-1",
        total_latency_ms=48.0,
        retrieval_latency_ms=14.2,
        generation_latency_ms=25.0,
    )
    ing_req = IngestionRequest(file_path="data/raw/motor_policy.pdf", document_id="doc-motor-01", request_id="req-2")
    ing_res = IngestionResponse(status="indexed", document_id="doc-motor-01", chunks_indexed=12, message="OK")

    assert health.status == "ok"
    assert emb_res.dimension == len(emb_res.embeddings[0])
    assert ret_res.chunks[0].metadata.document_id == "doc-motor-01"
    assert llm_res.model == "mock-llm"
    assert q_res.citations[0].page == 3
    assert ing_res.chunks_indexed == 12


def test_json_logger_includes_request_id_and_redacts_secrets(capsys):
    logger = get_logger("unit-test-svc", level="INFO")
    log_event(
        logger,
        "info",
        "request completed",
        request_id="req-test-42",
        latency_ms=19.5,
        api_key="super-secret-key",
    )
    captured = capsys.readouterr().out.strip().splitlines()[-1]
    parsed = json.loads(captured)

    assert parsed["service"] == "unit-test-svc"
    assert parsed["request_id"] == "req-test-42"
    assert parsed["latency_ms"] == 19.5
    assert parsed["api_key"] == "[REDACTED]"
