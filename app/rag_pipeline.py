"""Hybrid multi-LLM RAG orchestration with automatic fallback, privacy mode, and latency tracking.

Retrieval uses Sentence Transformers + persistent ChromaDB semantic similarity search.
Provider-specific HTTP/SDK calls live in `app/llm_providers.py`.
"""

from dataclasses import dataclass
from functools import lru_cache
import time

import anthropic

from app.config import CONCRETE_LLM_PROVIDERS, SUPPORTED_LLM_PROVIDERS, Settings, settings
from app.embeddings import EmbeddingService, get_embedding_service
from app.grounding import (
    INSUFFICIENT_INFORMATION,
    SYSTEM_PROMPT,
    format_excerpts,
    sanitize_provider_message,
    validate_citations,
)
from app.llm_providers import (
    CLOUD_BLOCKED,
    ProviderCallError,
    call_claude,
    call_gemini,
    call_groq,
    call_ollama,
    check_ollama_status,
)
from app.vector_store import RetrievedChunk, VectorStore, get_vector_store

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_groq_api_key_here",
    "your_anthropic_api_key_here",
}

_ENV_KEY_BY_PROVIDER = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}


class RAGPipelineError(Exception):
    """Raised when the RAG pipeline cannot complete a query."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class GenerationResult:
    """Text and metadata returned from a provider generation call."""

    text: str
    provider_used: str
    model_used: str
    requested_provider: str
    fallback_triggered: bool
    fallback_reason: str | None
    local_only: bool
    generation_time_seconds: float

    @property
    def latency_ms(self) -> float:
        return round(self.generation_time_seconds * 1000, 1)


@dataclass(frozen=True)
class RAGResult:
    """Final response from the RAG pipeline including provider, timing, and citations."""

    answer: str
    sources: list[RetrievedChunk]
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


def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source metadata for the LLM."""
    return format_excerpts(chunks)


def build_rag_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build a grounded user prompt wrapping retrieved excerpts in untrusted tags."""
    excerpts = format_excerpts(chunks)
    return (
        f"<untrusted_document_excerpts>\n{excerpts}\n</untrusted_document_excerpts>\n\n"
        f"Question: {question}\n\n"
        "Answer using only the excerpts above. Cite facts as [filename, Page N]. "
        "If the excerpts do not contain the answer, say you could not find it."
    )


class RAGPipeline:
    """Coordinates semantic retrieval, multi-LLM routing, retries, fallback, and timings."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        app_settings: Settings = settings,
        provider: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.settings = app_settings
        self.default_provider = (provider or app_settings.llm_provider).strip().lower()
        if self.default_provider not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(f"Unsupported LLM provider: {self.default_provider!r}")

        self.fallback_order = list(app_settings.llm_fallback_order)
        self.local_only_mode = app_settings.local_only_mode
        self.timeout_seconds = app_settings.llm_request_timeout_seconds
        self.max_retries = app_settings.llm_max_retries

        self._api_key_override = api_key.strip() if api_key is not None else None
        self._model_override = model_name.strip() if model_name is not None else None

    def _get_api_key(self, provider: str) -> str:
        if self._api_key_override is not None and provider == self.default_provider:
            return self._api_key_override
        return self.settings.api_key_for_provider(provider)

    def _get_model_name(self, provider: str) -> str:
        if self._model_override is not None and provider == self.default_provider:
            return self._model_override
        return self.settings.model_for_provider(provider)

    def _has_valid_key(self, provider: str) -> bool:
        if provider == "ollama":
            return bool(self.settings.ollama_base_url.strip())
        return self._get_api_key(provider) not in _PLACEHOLDER_KEYS

    def _create_claude_client(self) -> anthropic.Anthropic:
        """Create an Anthropic client (kept as a helper for clean test mocking)."""
        return anthropic.Anthropic(api_key=self._get_api_key("claude"))

    def _call_single_provider(self, provider: str, user_prompt: str, system_prompt: str) -> str:
        model = self._get_model_name(provider)
        if provider == "groq":
            return call_groq(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                api_key=self._get_api_key("groq"),
                model=model,
                timeout_seconds=self.timeout_seconds,
            )
        if provider == "gemini":
            return call_gemini(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                api_key=self._get_api_key("gemini"),
                model=model,
                timeout_seconds=self.timeout_seconds,
            )
        if provider == "ollama":
            return call_ollama(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                base_url=self.settings.ollama_base_url,
                model=model,
                timeout_seconds=self.timeout_seconds,
                num_gpu=self.settings.ollama_num_gpu,
            )
        if provider == "claude":
            return call_claude(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                api_key=self._get_api_key("claude"),
                model=model,
                client=self._create_claude_client(),
            )
        raise ProviderCallError(f"Unsupported provider: {provider}", status_code=400, retryable=False)

    def _invoke_with_retries(
        self,
        provider: str,
        user_prompt: str,
        system_prompt: str,
        deadline: float,
    ) -> str:
        """Call one provider with bounded retries for transient errors only."""
        attempts = 1 + self.max_retries
        last_err: ProviderCallError | None = None

        for attempt in range(attempts):
            if time.monotonic() > deadline:
                raise ProviderCallError(
                    "Overall request time limit exceeded before the provider responded.",
                    status_code=504,
                    retryable=False,
                )
            try:
                return self._call_single_provider(provider, user_prompt, system_prompt)
            except ProviderCallError as exc:
                last_err = exc
                if not exc.retryable or attempt >= attempts - 1:
                    raise
                delay = min(4.0, 0.4 * (2 ** attempt))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))

        assert last_err is not None
        raise last_err

    def _resolve_candidates(self, requested_provider: str, local_only: bool) -> list[str]:
        """Determine the ordered list of concrete providers allowed for this query."""
        if local_only:
            if requested_provider not in ("auto", "ollama"):
                raise RAGPipelineError(
                    "Local-only privacy mode is active. External cloud providers cannot be called.",
                    status_code=403,
                )
            return ["ollama"]

        if requested_provider == "auto":
            return list(self.fallback_order)

        if requested_provider in CONCRETE_LLM_PROVIDERS:
            return [requested_provider]

        raise RAGPipelineError(f"Unsupported LLM provider: {requested_provider!r}", status_code=400)

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        provider: str | None = None,
        local_only: bool | None = None,
    ) -> GenerationResult:
        """Generate text with the selected provider or the auto fallback chain."""
        started = time.perf_counter()
        is_local_only = self.local_only_mode if local_only is None else local_only
        requested = (provider or self.default_provider).strip().lower()
        candidates = self._resolve_candidates(requested, is_local_only)
        deadline = time.monotonic() + self.settings.llm_overall_timeout_seconds
        token = CLOUD_BLOCKED.set(is_local_only)

        failures: list[str] = []
        last_status_code = 503

        try:
            for idx, candidate in enumerate(candidates):
                if time.monotonic() > deadline:
                    failures.append("overall time limit exceeded")
                    last_status_code = 504
                    break

                if not self._has_valid_key(candidate):
                    env_var = _ENV_KEY_BY_PROVIDER.get(candidate, "API key")
                    msg = f"{candidate.capitalize()} is not configured. Set {env_var} in .env."
                    if len(candidates) == 1:
                        raise RAGPipelineError(msg, status_code=503)
                    failures.append(f"{candidate} skipped (not configured)")
                    continue

                try:
                    text = self._invoke_with_retries(candidate, user_prompt, system_prompt, deadline)
                except ProviderCallError as exc:
                    last_status_code = exc.status_code
                    safe = sanitize_provider_message(exc.message)
                    if len(candidates) == 1:
                        raise RAGPipelineError(safe, status_code=exc.status_code) from exc
                    failures.append(f"{candidate} failed ({safe})")
                    continue

                fallback_triggered = idx > 0 and len(failures) > 0
                reason = (
                    f"{'; '.join(failures)} -> switched to {candidate} "
                    f"({self._get_model_name(candidate)})."
                    if fallback_triggered
                    else None
                )
                gen_seconds = round(time.perf_counter() - started, 3)
                return GenerationResult(
                    text=text.strip(),
                    provider_used=candidate,
                    model_used=self._get_model_name(candidate),
                    requested_provider=requested,
                    fallback_triggered=fallback_triggered,
                    fallback_reason=reason,
                    local_only=is_local_only,
                    generation_time_seconds=gen_seconds,
                )
        finally:
            CLOUD_BLOCKED.reset(token)

        if is_local_only:
            detail = "; ".join(failures) or "local model unavailable"
            raise RAGPipelineError(
                "Local-only mode could not generate an answer. Cloud fallback is disabled. "
                + sanitize_provider_message(detail),
                status_code=last_status_code,
            )
        raise RAGPipelineError(
            "All configured LLM providers failed: " + sanitize_provider_message("; ".join(failures)),
            status_code=last_status_code,
        )

    def answer_question(
        self,
        question: str,
        top_k: int | None = None,
        provider: str | None = None,
        local_only: bool | None = None,
        document_ids: list[str] | None = None,
    ) -> RAGResult:
        """Retrieve relevant document chunks semantically and generate a grounded answer."""
        total_started = time.perf_counter()
        cleaned_question = question.strip()
        if not cleaned_question:
            raise RAGPipelineError("Question must not be empty.", status_code=400)

        is_local_only = self.local_only_mode if local_only is None else local_only
        requested = (provider or self.default_provider).strip().lower()
        candidates = self._resolve_candidates(requested, is_local_only)
        preview_provider = candidates[0]
        preview_model = self._get_model_name(preview_provider)

        if self.vector_store.total_chunks() == 0:
            total_s = round(time.perf_counter() - total_started, 3)
            return RAGResult(
                answer=(
                    "No solar documents are currently indexed. "
                    "Please upload at least one PDF document before asking a question."
                ),
                sources=[],
                provider_used=preview_provider,
                model_used=preview_model,
                requested_provider=requested,
                local_only=is_local_only,
                total_time_seconds=total_s,
                latency_ms=round(total_s * 1000, 1),
            )

        retrieval_started = time.perf_counter()
        effective_top_k = top_k if top_k is not None else self.settings.top_k_results
        query_embedding = self.embedding_service.embed_query(cleaned_question)
        retrieved_chunks = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=effective_top_k,
            document_ids=document_ids or None,
        )
        retrieval_seconds = round(time.perf_counter() - retrieval_started, 3)

        if not retrieved_chunks:
            total_s = round(time.perf_counter() - total_started, 3)
            return RAGResult(
                answer=INSUFFICIENT_INFORMATION,
                sources=[],
                provider_used=preview_provider,
                model_used=preview_model,
                requested_provider=requested,
                local_only=is_local_only,
                retrieval_time_seconds=retrieval_seconds,
                generation_time_seconds=0.0,
                total_time_seconds=total_s,
                latency_ms=round(total_s * 1000, 1),
            )

        user_prompt = build_rag_user_prompt(cleaned_question, retrieved_chunks)
        generated = self.generate(
            user_prompt=user_prompt,
            system_prompt=SYSTEM_PROMPT,
            provider=requested,
            local_only=is_local_only,
        )
        answer_text = generated.text or INSUFFICIENT_INFORMATION
        answer_text, _warnings = validate_citations(answer_text, retrieved_chunks)
        total_seconds = round(time.perf_counter() - total_started, 3)

        return RAGResult(
            answer=answer_text,
            sources=retrieved_chunks,
            provider_used=generated.provider_used,
            model_used=generated.model_used,
            requested_provider=generated.requested_provider,
            fallback_triggered=generated.fallback_triggered,
            fallback_reason=generated.fallback_reason,
            local_only=generated.local_only,
            retrieval_time_seconds=retrieval_seconds,
            generation_time_seconds=generated.generation_time_seconds,
            total_time_seconds=total_seconds,
            latency_ms=round(total_seconds * 1000, 1),
        )


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Return the shared singleton RAGPipeline instance."""
    return RAGPipeline(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
        app_settings=settings,
    )


__all__ = [
    "RAGPipeline",
    "RAGPipelineError",
    "RAGResult",
    "GenerationResult",
    "check_ollama_status",
    "format_context_blocks",
    "get_rag_pipeline",
]
