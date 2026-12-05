from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str


class ChunkMetadata(BaseModel):
    document_id: str = Field(..., min_length=1)
    source_file: Optional[str] = None
    page: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = None
    chunk_id: Optional[str] = None


class RetrievedChunk(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    score: float = 0.0
    metadata: ChunkMetadata


class SourceCitation(BaseModel):
    document_id: str = Field(..., min_length=1)
    source_file: Optional[str] = None
    page: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = None
    chunk_id: Optional[str] = None


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    request_id: Optional[str] = None


class EmbeddingResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dimension: int = Field(..., ge=1)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)


class RetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    request_id: Optional[str] = None


class RetrievalResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)


class LLMChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    request_id: Optional[str] = None


class LLMChatResponse(BaseModel):
    reply: str
    model: str = "mock-llm"
    latency_ms: Optional[float] = Field(default=None, ge=0.0)


class QueryRequest(BaseModel):
    question: Optional[str] = Field(default=None, min_length=1)
    query: Annotated[Optional[str], Field(min_length=1, deprecated=True)] = None
    top_k: int = Field(default=5, ge=1, le=50)
    request_id: Optional[str] = None

    @model_validator(mode="after")
    def _normalize(self):
        question = self.question
        query = self.__dict__["query"]
        if question and query and question != query:
            raise ValueError("Provide only one of 'question' or 'query'")
        if not question and not query:
            raise ValueError("One of 'question' or 'query' is required")
        self.__dict__["question"] = question or query
        return self


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    abstained: bool = False
    request_id: Optional[str] = None
    total_latency_ms: Optional[float] = Field(default=None, ge=0.0)
    retrieval_latency_ms: Optional[float] = Field(default=None, ge=0.0)
    generation_latency_ms: Optional[float] = Field(default=None, ge=0.0)


class IngestionRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    document_id: Optional[str] = None
    request_id: Optional[str] = None


class IngestionResponse(BaseModel):
    status: Literal["indexed", "duplicate", "failed"]
    document_id: str
    chunks_indexed: int = Field(default=0, ge=0)
    message: Optional[str] = None


class IngestResponse(BaseModel):
    status: Literal["indexed", "duplicate", "failed"]
    doc_id: str | None = None
    doc_name: str | None = None
    chunks: int = 0
    error: str | None = None
    request_id: str | None = None


class DocumentInfo(BaseModel):
    doc_id: str
    doc_name: str
    page_count: int
    chunk_count: int
    ingested_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
