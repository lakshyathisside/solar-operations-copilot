"""Pydantic schemas defining the FastAPI request and response contracts."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator

from app.config import settings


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
        description="Natural-language question about the uploaded solar documents.",
        examples=["What is the linear power warranty period for the solar module?"],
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
