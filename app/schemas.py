"""Pydantic schemas defining the FastAPI request and response contracts."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator

from app.config import settings


class ChatTurn(BaseModel):
    """One prior user or assistant message."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class UploadResponse(BaseModel):
    """Response returned after uploading and indexing a PDF document."""

    document_id: str
    filename: str
    total_pages: int
    extracted_pages: int
    chunks_created: int
    already_indexed: bool
    message: str


class AskRequest(BaseModel):
    """Request payload for asking a natural-language question."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural-language question about the uploaded documents.",
        examples=["What is the open-circuit voltage of the module?"],
    )
    top_k: int = Field(
        default=settings.top_k_results,
        ge=1,
        le=20,
        description="Number of most relevant document chunks to retrieve.",
    )
    provider: Literal["auto", "groq", "gemini", "ollama", "claude"] | None = Field(
        default=None,
        description="Optional LLM provider override ('auto' enables Groq -> Gemini -> Ollama fallback).",
    )
    local_only: bool | None = Field(
        default=None,
        description="When true, forces local-only Ollama inference and blocks all external API calls.",
    )
    retrieval_mode: Literal["semantic", "hybrid", "hybrid_rerank"] | None = Field(
        default=None,
        description="semantic, hybrid (BM25 + vectors), or hybrid_rerank.",
    )
    document_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Optional document ids. Empty means search every indexed document.",
    )
    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=12,
        description="Prior turns used only to resolve follow-up questions.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class SourceReference(BaseModel):
    """Metadata and excerpt for a retrieved chunk supporting an answer."""

    document_id: str
    filename: str
    page_number: int
    similarity_score: float
    excerpt: str


class AskResponse(BaseModel):
    """Response returned by the /ask RAG endpoint."""

    question: str
    answer: str
    provider_used: str
    model_used: str
    requested_provider: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    local_only: bool = False
    retrieval_time_seconds: float = 0.0
    generation_time_seconds: float = 0.0
    total_time_seconds: float = 0.0
    latency_ms: float = 0.0
    sources: list[SourceReference]


class DocumentInfo(BaseModel):
    """Summary metadata for a single indexed PDF document."""

    document_id: str
    filename: str
    total_pages: int
    chunk_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    """Response returned by GET /documents."""

    total_documents: int
    total_chunks: int
    documents: list[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    """Response returned by DELETE /documents/{document_id}."""

    document_id: str
    deleted_chunks: int
    message: str


class ProviderStatus(BaseModel):
    """Availability status for one configured LLM provider."""

    configured: bool
    reachable: bool | None = None
    model: str
    is_local: bool = False


class HealthResponse(BaseModel):
    """Application health and readiness status."""

    status: str
    embedding_model: str
    embedding_model_loaded: bool
    llm_provider: str
    llm_model: str
    api_key_configured: bool
    local_only_mode: bool
    fallback_order: list[str]
    providers: dict[str, ProviderStatus]
    indexed_documents: int
    indexed_chunks: int
    retrieval_mode: str = "semantic"
    bm25_chunks: int = 0
    reranker_cached: bool = False


class SummarizeRequest(BaseModel):
    """Request a summary of one or more indexed documents."""

    document_ids: list[str] = Field(..., min_length=1, max_length=20)
    style: Literal["short", "detailed", "bullets", "executive", "takeaways", "custom"] = "short"
    custom_instruction: str | None = Field(default=None, max_length=1000)
    provider: Literal["auto", "groq", "gemini", "ollama", "claude"] | None = None
    local_only: bool | None = None


class SummarizeResponse(BaseModel):
    """Summary plus the provider that wrote it."""

    summary: str
    style: str
    document_ids: list[str]
    filenames: list[str]
    chunks_covered: int
    map_reduce: bool
    provider_used: str
    model_used: str
    requested_provider: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    local_only: bool = False
    latency_ms: float = 0


class EvaluationRunRequest(BaseModel):
    """Optional limits for an evaluation run."""

    k: int = Field(default=4, ge=1, le=10)
    include_rerank: bool = True
    generation_limit: int = Field(default=4, ge=1, le=8)
    provider: Literal["auto", "groq", "gemini", "ollama", "claude"] | None = None
