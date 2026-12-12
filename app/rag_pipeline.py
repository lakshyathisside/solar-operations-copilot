"""Hybrid multi-LLM RAG orchestration with automatic fallback and local privacy mode.

Supports:
- Primary cloud provider: Groq (free tier)
- Secondary cloud provider: Google Gemini (free tier)
- Local fallback & privacy provider: Ollama (local GPU/CPU)
- Optional Anthropic Claude support

When `provider="auto"`, requests run in `fallback_order` (default:
groq -> gemini -> ollama) with bounded retries on transient errors and
automatic failover on rate limits, timeouts, server errors, or missing models.
When `local_only=True`, all external API calls are blocked and only Ollama is used.
"""

from dataclasses import dataclass
from functools import lru_cache
import time

import anthropic
import requests

from app.config import (
    CONCRETE_LLM_PROVIDERS,
    SUPPORTED_LLM_PROVIDERS,
    Settings,
    settings,
)
from app.embeddings import EmbeddingService, get_embedding_service
from app.vector_store import RetrievedChunk, VectorStore, get_vector_store

SYSTEM_PROMPT = """You are the Solar Operations Copilot, an AI technical assistant for solar installation and operations teams.

Strict grounding rules:
1. Answer the user's question ONLY using the supplied document excerpts.
2. NEVER use outside knowledge, assumptions, or estimates.
3. NEVER invent product specifications, electrical ratings, torque values, clearances, or warranty terms.
4. If the supplied excerpts do not contain enough information to answer the question, state clearly:
   "I could not find that information in the uploaded solar documents."
5. Cite the document filename and page number(s) that support each key fact, using the format [filename, Page X].
6. Keep answers clear, concise, and structured for field and operations engineers."""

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


class _ProviderCallError(Exception):
    """Internal provider failure used to decide retry vs. fallback."""

    def __init__(self, message: str, status_code: int = 502, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class RAGResult:
    """Final response from the RAG pipeline including provider and source metadata."""

    answer: str
    sources: list[RetrievedChunk]
    provider_used: str
    model_used: str
    requested_provider: str
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    local_only: bool = False


def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source metadata for the LLM."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Excerpt {idx} | File: {chunk.filename} | Page: {chunk.page_number} | "
            f"Similarity: {chunk.similarity_score:.4f}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def check_ollama_status(base_url: str, model_name: str, timeout: float = 2.0) -> tuple[bool, bool]:
    """Check whether Ollama is reachable locally and whether `model_name` is pulled."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return False, False
        models = resp.json().get("models") or []
        available_names = {str(m.get("name", "")) for m in models}
        # Accept exact match or tagless match if ":latest" is omitted/present.
        model_ready = model_name in available_names or f"{model_name}:latest" in available_names
        return True, model_ready
    except (requests.RequestException, ValueError):
        return False, False


def _extract_http_error_message(resp: requests.Response) -> str:
    """Extract a readable error description from a JSON or plain-text HTTP error."""
    try:
        payload = resp.json()
        err = payload.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or payload)
        if err:
            return str(err)
    except ValueError:
        pass
    return resp.text[:300] or f"HTTP {resp.status_code}"


def _classify_http_error(resp: requests.Response, provider_label: str, env_var: str) -> None:
    """Raise _ProviderCallError with accurate status_code and retryability."""
    if resp.status_code < 400:
        return

    detail = _extract_http_error_message(resp)
    lower_detail = detail.lower()

    if resp.status_code in (401, 403) or (
        resp.status_code == 400 and ("api key" in lower_detail or "api_key" in lower_detail)
    ):
        raise _ProviderCallError(
            f"Invalid {provider_label} API credentials. Verify {env_var} in .env.",
            status_code=401,
            retryable=False,
        )
    if resp.status_code == 429:
        raise _ProviderCallError(
            f"{provider_label} rate limit exceeded (HTTP 429).",
            status_code=429,
            retryable=False,
        )
    if resp.status_code == 404 or "model" in lower_detail and "not found" in lower_detail:
        raise _ProviderCallError(
            f"{provider_label} model unavailable ({resp.status_code}): {detail}",
            status_code=503,
            retryable=False,
        )
    if resp.status_code >= 500 or resp.status_code == 408:
        raise _ProviderCallError(
            f"{provider_label} server error (HTTP {resp.status_code}): {detail}",
            status_code=502,
            retryable=True,
        )
    raise _ProviderCallError(
        f"{provider_label} returned HTTP {resp.status_code}: {detail}",
        status_code=502,
        retryable=False,
    )


class RAGPipeline:
    """Coordinates semantic retrieval, multi-LLM routing, retries, and fallback."""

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

        # Optional per-instance overrides (useful in unit tests or single-provider usage).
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

    def _call_groq(self, user_prompt: str) -> str:
        api_key = self._get_api_key("groq")
        model = self._get_model_name("groq")
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise _ProviderCallError(
                f"Groq request timed out after {self.timeout_seconds}s.",
                status_code=504,
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            raise _ProviderCallError(
                f"Could not connect to Groq API: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

        _classify_http_error(resp, "Groq", "GROQ_API_KEY")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content", "")).strip()

    def _call_gemini(self, user_prompt: str) -> str:
        api_key = self._get_api_key("gemini")
        model = self._get_model_name("gemini")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
        }
        try:
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise _ProviderCallError(
                f"Gemini request timed out after {self.timeout_seconds}s.",
                status_code=504,
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            raise _ProviderCallError(
                f"Could not connect to Gemini API: {exc}",
                status_code=502,
                retryable=True,
            ) from exc

        _classify_http_error(resp, "Gemini", "GEMINI_API_KEY")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()

    def _call_ollama(self, user_prompt: str) -> str:
        model = self._get_model_name("ollama")
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
        except requests.Timeout as exc:
            raise _ProviderCallError(
                f"Ollama request timed out after {self.timeout_seconds}s.",
                status_code=504,
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            raise _ProviderCallError(
                f"Could not reach local Ollama at {self.settings.ollama_base_url}. "
                "Make sure Ollama is running ('ollama serve').",
                status_code=503,
                retryable=True,
            ) from exc

        if resp.status_code == 404:
            raise _ProviderCallError(
                f"Local Ollama model '{model}' is not installed. Run 'ollama pull {model}'.",
                status_code=503,
                retryable=False,
            )
        if resp.status_code >= 500:
            raise _ProviderCallError(
                f"Ollama server error (HTTP {resp.status_code}): {_extract_http_error_message(resp)}",
                status_code=502,
                retryable=True,
            )
        if resp.status_code >= 400:
            raise _ProviderCallError(
                f"Ollama returned HTTP {resp.status_code}: {_extract_http_error_message(resp)}",
                status_code=502,
                retryable=False,
            )

        data = resp.json()
        message = data.get("message") or {}
        return str(message.get("content", "")).strip()

    def _call_claude(self, user_prompt: str) -> str:
        client = self._create_claude_client()
        model = self._get_model_name("claude")
        try:
            response = client.messages.create(
                model=model,
                max_tokens=1024,
                temperature=0.0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except anthropic.AuthenticationError as exc:
            raise _ProviderCallError(
                "Invalid Anthropic API credentials. Verify ANTHROPIC_API_KEY in .env.",
                status_code=401,
                retryable=False,
            ) from exc
        except anthropic.RateLimitError as exc:
            raise _ProviderCallError(
                "Anthropic rate limit exceeded (HTTP 429).",
                status_code=429,
                retryable=False,
            ) from exc
        except anthropic.APITimeoutError as exc:
            raise _ProviderCallError(
                "Anthropic API request timed out.",
                status_code=504,
                retryable=True,
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise _ProviderCallError(
                "Could not connect to Anthropic API.",
                status_code=502,
                retryable=True,
            ) from exc
        except anthropic.APIStatusError as exc:
            raise _ProviderCallError(
                f"Anthropic API error (HTTP {exc.status_code}): {exc}",
                status_code=502,
                retryable=exc.status_code >= 500,
            ) from exc
        except anthropic.APIError as exc:
            raise _ProviderCallError(
                f"Anthropic API error: {exc}",
                status_code=502,
                retryable=False,
            ) from exc

        answer_parts = [
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ]
        return "\n".join(answer_parts).strip()

    def _invoke_with_retries(self, provider: str, user_prompt: str) -> str:
        """Invoke a single concrete provider with bounded retries for transient failures."""
        provider_dispatch = {
            "groq": self._call_groq,
            "gemini": self._call_gemini,
            "ollama": self._call_ollama,
            "claude": self._call_claude,
        }
        call_fn = provider_dispatch[provider]
        attempts = 1 + self.max_retries

        last_err: _ProviderCallError | None = None
        for attempt in range(attempts):
            try:
                return call_fn(user_prompt)
            except _ProviderCallError as exc:
                last_err = exc
                if not exc.retryable or attempt >= attempts - 1:
                    raise
                time.sleep(0.35 * (attempt + 1))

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

    def answer_question(
        self,
        question: str,
        top_k: int | None = None,
        provider: str | None = None,
        local_only: bool | None = None,
    ) -> RAGResult:
        """Retrieve relevant document chunks and generate a grounded answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise RAGPipelineError("Question must not be empty.", status_code=400)

        is_local_only = self.local_only_mode if local_only is None else local_only
        requested = (provider or self.default_provider).strip().lower()
        candidates = self._resolve_candidates(requested, is_local_only)

        active_preview_provider = candidates[0]
        active_preview_model = self._get_model_name(active_preview_provider)

        if self.vector_store.total_chunks() == 0:
            return RAGResult(
                answer=(
                    "No solar documents are currently indexed. "
                    "Please upload at least one PDF document before asking a question."
                ),
                sources=[],
                provider_used=active_preview_provider,
                model_used=active_preview_model,
                requested_provider=requested,
                fallback_triggered=False,
                fallback_reason=None,
                local_only=is_local_only,
            )

        effective_top_k = top_k if top_k is not None else self.settings.top_k_results
        query_embedding = self.embedding_service.embed_query(cleaned_question)
        retrieved_chunks = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=effective_top_k,
        )

        if not retrieved_chunks:
            return RAGResult(
                answer="I could not find that information in the uploaded solar documents.",
                sources=[],
                provider_used=active_preview_provider,
                model_used=active_preview_model,
                requested_provider=requested,
                fallback_triggered=False,
                fallback_reason=None,
                local_only=is_local_only,
            )

        context_text = format_context_blocks(retrieved_chunks)
        user_prompt = (
            f"Document Excerpts:\n{context_text}\n\n"
            f"Question: {cleaned_question}\n\n"
            "Provide a grounded answer based strictly on the excerpts above."
        )

        failures: list[str] = []
        last_status_code = 503

        for idx, candidate in enumerate(candidates):
            if not self._has_valid_key(candidate):
                env_var = _ENV_KEY_BY_PROVIDER.get(candidate, "API key")
                msg = f"{candidate.capitalize()} API key is missing. Set {env_var} in your .env file."
                if len(candidates) == 1:
                    raise RAGPipelineError(msg, status_code=503)
                failures.append(f"{candidate} skipped (API key not configured)")
                continue

            try:
                answer_text = self._invoke_with_retries(candidate, user_prompt)
            except _ProviderCallError as exc:
                last_status_code = exc.status_code
                if len(candidates) == 1:
                    raise RAGPipelineError(exc.message, status_code=exc.status_code) from exc
                failures.append(f"{candidate} failed ({exc.message})")
                continue

            if not answer_text:
                answer_text = "I could not find that information in the uploaded solar documents."

            fallback_triggered = idx > 0 and len(failures) > 0
            fallback_reason = (
                f"{'; '.join(failures)} -> switched to {candidate} ({self._get_model_name(candidate)})."
                if fallback_triggered
                else None
            )

            return RAGResult(
                answer=answer_text,
                sources=retrieved_chunks,
                provider_used=candidate,
                model_used=self._get_model_name(candidate),
                requested_provider=requested,
                fallback_triggered=fallback_triggered,
                fallback_reason=fallback_reason,
                local_only=is_local_only,
            )

        raise RAGPipelineError(
            f"All configured LLM providers failed: {'; '.join(failures)}",
            status_code=last_status_code,
        )


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Return the shared singleton RAGPipeline instance."""
    return RAGPipeline(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
        app_settings=settings,
    )
