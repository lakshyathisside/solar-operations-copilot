"""FastAPI backend for the AI Knowledge & Analytics Assistant.

Document upload, hybrid retrieval, multi-LLM answers, summaries, and evaluation
all stay on 127.0.0.1. This is a local portfolio service, not a hardened
production deployment.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import CONCRETE_LLM_PROVIDERS, settings
from app.embeddings import get_embedding_service
from app.pdf_processor import (
    PDFProcessingError,
    compute_file_hash,
    extract_text_from_pdf,
    sanitize_filename,
    save_uploaded_pdf,
    validate_pdf_upload,
)
from app.rag_pipeline import RAGPipelineError, check_ollama_status, get_rag_pipeline
from app.schemas import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    ProviderStatus,
    SourceReference,
    SummarizeRequest,
    SummarizeResponse,
    UploadResponse,
)
from app.summarizer import summarize_documents
from app.text_chunker import chunk_document
from app.vector_store import get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared persistent storage and embedding model on startup."""
    vector_store = get_vector_store()
    embedding_service = get_embedding_service()
    # Warm up the embedding model once at startup so the first request is fast.
    embedding_service.embed_query("solar operations warmup")
    _ = vector_store.total_chunks()
    yield


app = FastAPI(
    title="AI-Powered Solar Operations Copilot",
    description=(
        "Hybrid multi-LLM RAG technical assistant for solar installation companies. "
        "Upload solar manuals, inverter specs, and warranty PDFs, then ask "
        "context-grounded questions with automatic fallback and local-only mode."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service readiness, provider status, and index counts (no secret keys)."""
    vector_store = get_vector_store()
    embedding_service = get_embedding_service()
    documents = vector_store.list_documents()

    ollama_reachable, ollama_model_ready = check_ollama_status(
        base_url=settings.ollama_base_url,
        model_name=settings.ollama_model,
    )

    provider_statuses: dict[str, ProviderStatus] = {}
    for prov in CONCRETE_LLM_PROVIDERS:
        if prov == "ollama":
            provider_statuses[prov] = ProviderStatus(
                configured=ollama_model_ready,
                reachable=ollama_reachable,
                model=settings.ollama_model,
                is_local=True,
            )
        else:
            provider_statuses[prov] = ProviderStatus(
                configured=settings.is_provider_configured(prov),
                reachable=None,
                model=settings.model_for_provider(prov),
                is_local=False,
            )

    return HealthResponse(
        status="ok",
        embedding_model=settings.embedding_model_name,
        embedding_model_loaded=embedding_service.is_loaded,
        llm_provider=settings.llm_provider,
        llm_model=settings.active_llm_model,
        api_key_configured=settings.is_api_key_configured,
        local_only_mode=settings.local_only_mode,
        fallback_order=list(settings.llm_fallback_order),
        providers=provider_statuses,
        indexed_documents=len(documents),
        indexed_chunks=vector_store.total_chunks(),
    )


@app.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
async def upload_document(
    response: Response,
    file: UploadFile = File(..., description="Solar PDF document to upload and index"),
) -> UploadResponse:
    """Validate, extract, chunk, embed, and persistently store a PDF document."""
    filename = file.filename or ""
    file_bytes = await file.read()

    try:
        validate_pdf_upload(
            filename=filename,
            file_bytes=file_bytes,
            max_size_bytes=settings.max_file_size_bytes,
        )

        # Check SHA-256 hash before extracting/embedding to avoid duplicate work.
        file_hash = compute_file_hash(file_bytes)
        document_id = file_hash[:16]
        vector_store = get_vector_store()

        if vector_store.document_exists(document_id):
            existing_docs = {doc.document_id: doc for doc in vector_store.list_documents()}
            existing = existing_docs.get(document_id)
            response.status_code = status.HTTP_200_OK
            return UploadResponse(
                document_id=document_id,
                filename=existing.filename if existing else sanitize_filename(filename),
                total_pages=existing.total_pages if existing else 0,
                extracted_pages=existing.total_pages if existing else 0,
                chunks_created=existing.chunk_count if existing else 0,
                already_indexed=True,
                message="This PDF is already indexed in the knowledge base; skipped duplicate indexing.",
            )

        extracted_doc = extract_text_from_pdf(filename=filename, file_bytes=file_bytes)
    except PDFProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    chunks = chunk_document(
        document=extracted_doc,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No text chunks could be generated from the PDF.",
        )

    embedding_service = get_embedding_service()
    embeddings = embedding_service.embed_texts([chunk.text for chunk in chunks])

    save_uploaded_pdf(
        file_bytes=file_bytes,
        filename=extracted_doc.filename,
        upload_dir=settings.upload_dir,
        document_id=extracted_doc.document_id,
    )
    chunks_stored, already_indexed = vector_store.add_document_chunks(
        chunks=chunks,
        embeddings=embeddings,
    )

    return UploadResponse(
        document_id=extracted_doc.document_id,
        filename=extracted_doc.filename,
        total_pages=extracted_doc.total_pages,
        extracted_pages=len(extracted_doc.pages),
        chunks_created=chunks_stored,
        already_indexed=already_indexed,
        message=f"Successfully indexed '{extracted_doc.filename}' into {chunks_stored} chunks.",
    )


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
def list_documents() -> DocumentListResponse:
    """List all uploaded PDFs currently stored in ChromaDB."""
    vector_store = get_vector_store()
    docs = vector_store.list_documents()
    return DocumentListResponse(
        total_documents=len(docs),
        total_chunks=vector_store.total_chunks(),
        documents=[
            DocumentInfo(
                document_id=doc.document_id,
                filename=doc.filename,
                total_pages=doc.total_pages,
                chunk_count=doc.chunk_count,
                uploaded_at=doc.uploaded_at,
            )
            for doc in docs
        ],
    )


@app.delete(
    "/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    tags=["Documents"],
)
def delete_document(document_id: str) -> DeleteDocumentResponse:
    """Delete a document's chunks from ChromaDB and remove its saved PDF file."""
    vector_store = get_vector_store()
    deleted_chunks = vector_store.delete_document(
        document_id=document_id,
        upload_dir=settings.upload_dir,
    )
    if deleted_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )

    return DeleteDocumentResponse(
        document_id=document_id,
        deleted_chunks=deleted_chunks,
        message=f"Deleted document '{document_id}' and {deleted_chunks} associated chunk(s).",
    )


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def ask_question(payload: AskRequest) -> AskResponse:
    """Retrieve relevant chunks from ChromaDB and generate a grounded answer."""
    pipeline = get_rag_pipeline()
    try:
        result = pipeline.answer_question(
            question=payload.question,
            top_k=payload.top_k,
            provider=payload.provider,
            local_only=payload.local_only,
        )
    except RAGPipelineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return AskResponse(
        question=payload.question,
        answer=result.answer,
        provider_used=result.provider_used,
        model_used=result.model_used,
        requested_provider=result.requested_provider,
        fallback_triggered=result.fallback_triggered,
        fallback_reason=result.fallback_reason,
        local_only=result.local_only,
        retrieval_time_seconds=result.retrieval_time_seconds,
        generation_time_seconds=result.generation_time_seconds,
        total_time_seconds=result.total_time_seconds,
        latency_ms=result.latency_ms,
        sources=[
            SourceReference(
                document_id=src.document_id,
                filename=src.filename,
                page_number=src.page_number,
                similarity_score=src.similarity_score,
                excerpt=src.text,
            )
            for src in result.sources
        ],
    )


@app.post("/summarize", response_model=SummarizeResponse, tags=["RAG"])
def summarize_endpoint(payload: SummarizeRequest) -> SummarizeResponse:
    """Generate a grounded short, detailed, or key-takeaways summary for selected PDF(s)."""
    pipeline = get_rag_pipeline()
    vector_store = get_vector_store()
    try:
        summary_data = summarize_documents(
            pipeline=pipeline,
            vector_store=vector_store,
            document_ids=payload.document_ids,
            style=payload.style,
            custom_instruction=payload.custom_instruction,
            provider=payload.provider,
            local_only=payload.local_only,
        )
    except RAGPipelineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return SummarizeResponse(**summary_data)
