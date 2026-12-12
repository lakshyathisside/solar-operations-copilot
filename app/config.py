"""Centralized application configuration loaded from environment variables.

Using a single configuration module prevents magic numbers and hardcoded
settings across the codebase and ensures both indexing and querying use
the exact same embedding model, chunking settings, and storage paths.
"""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve the repository root (one level above the `app/` folder).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load variables from `.env` in the project root if present.
load_dotenv(PROJECT_ROOT / ".env")

CONCRETE_LLM_PROVIDERS = ("groq", "gemini", "ollama", "claude")
SUPPORTED_LLM_PROVIDERS = ("auto",) + CONCRETE_LLM_PROVIDERS

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_groq_api_key_here",
    "your_anthropic_api_key_here",
}


def _resolve_path(raw_path: str) -> Path:
    """Resolve relative paths against PROJECT_ROOT so CWD does not matter."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _get_int_env(name: str, default: int) -> int:
    """Read an integer environment variable with a clear error on invalid input."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def _get_bool_env(name: str, default: bool) -> bool:
    """Read a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_float_env(name: str, default: float) -> float:
    """Read a float environment variable with a clear error on invalid input."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _parse_fallback_order(raw: str) -> tuple[str, ...]:
    """Parse and validate comma-separated fallback provider order."""
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not items:
        return ("groq", "gemini", "ollama")

    seen: list[str] = []
    for item in items:
        if item not in CONCRETE_LLM_PROVIDERS:
            supported = ", ".join(CONCRETE_LLM_PROVIDERS)
            raise ValueError(
                f"LLM_FALLBACK_ORDER contains unsupported provider {item!r}. "
                f"Supported: {supported}."
            )
        if item not in seen:
            seen.append(item)
    return tuple(seen)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the AI Knowledge & Analytics Assistant."""

    llm_provider: str
    llm_fallback_order: tuple[str, ...]
    local_only_mode: bool
    llm_request_timeout_seconds: int
    llm_max_retries: int
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    ollama_base_url: str
    ollama_model: str
    ollama_num_gpu: int
    anthropic_api_key: str
    claude_model: str
    embedding_model_name: str
    chunk_size: int
    chunk_overlap: int
    top_k_results: int
    retrieval_mode: str
    semantic_candidates: int
    bm25_candidates: int
    rrf_k: int
    rerank_enabled: bool
    rerank_model_name: str
    min_similarity: float
    min_rerank_score: float
    llm_overall_timeout_seconds: int
    max_history_turns: int
    summary_batch_chars: int
    max_file_size_mb: int
    upload_dir: Path
    chroma_db_dir: Path
    chroma_collection_name: str
    bm25_index_path: Path
    backend_url: str

    def __post_init__(self) -> None:
        if self.llm_provider not in SUPPORTED_LLM_PROVIDERS:
            supported = ", ".join(SUPPORTED_LLM_PROVIDERS)
            raise ValueError(
                f"LLM_PROVIDER must be one of ({supported}), got {self.llm_provider!r}."
            )
        if self.llm_request_timeout_seconds <= 0:
            raise ValueError("LLM_REQUEST_TIMEOUT_SECONDS must be greater than 0.")
        if self.llm_max_retries < 0:
            raise ValueError("LLM_MAX_RETRIES must be >= 0.")
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and strictly less than CHUNK_SIZE.")
        if self.top_k_results <= 0:
            raise ValueError("TOP_K_RESULTS must be greater than 0.")
        if self.retrieval_mode not in {"semantic", "hybrid", "hybrid_rerank"}:
            raise ValueError(
                "RETRIEVAL_MODE must be semantic, hybrid, or hybrid_rerank, "
                f"got {self.retrieval_mode!r}."
            )
        if self.semantic_candidates <= 0 or self.bm25_candidates <= 0:
            raise ValueError("SEMANTIC_CANDIDATES and BM25_CANDIDATES must be greater than 0.")
        if self.rrf_k <= 0:
            raise ValueError("RRF_K must be greater than 0.")
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ValueError("MIN_SIMILARITY must be between 0 and 1.")
        if self.llm_overall_timeout_seconds <= 0:
            raise ValueError("LLM_OVERALL_TIMEOUT_SECONDS must be greater than 0.")
        if self.max_history_turns <= 0:
            raise ValueError("MAX_HISTORY_TURNS must be greater than 0.")
        if self.summary_batch_chars < 1000:
            raise ValueError("SUMMARY_BATCH_CHARS must be at least 1000.")
        if self.max_file_size_mb <= 0:
            raise ValueError("MAX_FILE_SIZE_MB must be greater than 0.")

        # Ensure persistent data directories exist on startup.
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_db_dir.mkdir(parents=True, exist_ok=True)
        self.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    def api_key_for_provider(self, provider: str) -> str:
        """Return configured API key for a concrete cloud provider (empty for ollama)."""
        return {
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
            "claude": self.anthropic_api_key,
            "ollama": "",
        }.get(provider, "").strip()

    def model_for_provider(self, provider: str) -> str:
        """Return configured model identifier for a concrete provider."""
        if provider == "auto":
            primary = self.llm_fallback_order[0]
            return self.model_for_provider(primary)
        return {
            "gemini": self.gemini_model,
            "groq": self.groq_model,
            "ollama": self.ollama_model,
            "claude": self.claude_model,
        }[provider]

    def is_provider_configured(self, provider: str) -> bool:
        """Return True if a concrete provider has credentials (or is local Ollama)."""
        if provider == "ollama":
            return bool(self.ollama_base_url.strip())
        if provider == "auto":
            return any(self.is_provider_configured(p) for p in self.llm_fallback_order)
        return self.api_key_for_provider(provider) not in _PLACEHOLDER_KEYS

    @property
    def active_api_key(self) -> str:
        """API key for the currently selected LLM provider (or primary fallback)."""
        target = self.llm_fallback_order[0] if self.llm_provider == "auto" else self.llm_provider
        return self.api_key_for_provider(target)

    @property
    def active_llm_model(self) -> str:
        """Model identifier for the currently selected LLM provider."""
        if self.local_only_mode:
            return self.ollama_model
        return self.model_for_provider(self.llm_provider)

    @property
    def is_api_key_configured(self) -> bool:
        """Return True if the active provider (or any fallback provider) is ready."""
        if self.local_only_mode:
            return True
        return self.is_provider_configured(self.llm_provider)


def load_settings() -> Settings:
    """Build a Settings instance from the current environment."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        llm_fallback_order=_parse_fallback_order(
            os.getenv("LLM_FALLBACK_ORDER", "groq,gemini,ollama")
        ),
        local_only_mode=_get_bool_env("LOCAL_ONLY_MODE", False),
        llm_request_timeout_seconds=_get_int_env("LLM_REQUEST_TIMEOUT_SECONDS", 45),
        llm_max_retries=_get_int_env("LLM_MAX_RETRIES", 1),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip(),
        ollama_num_gpu=_get_int_env("OLLAMA_NUM_GPU", -1),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        claude_model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514").strip(),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip(),
        chunk_size=_get_int_env("CHUNK_SIZE", 800),
        chunk_overlap=_get_int_env("CHUNK_OVERLAP", 150),
        top_k_results=_get_int_env("TOP_K_RESULTS", 4),
        retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower(),
        semantic_candidates=_get_int_env("SEMANTIC_CANDIDATES", 8),
        bm25_candidates=_get_int_env("BM25_CANDIDATES", 8),
        rrf_k=_get_int_env("RRF_K", 60),
        rerank_enabled=_get_bool_env("RERANK_ENABLED", True),
        rerank_model_name=os.getenv(
            "RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip(),
        min_similarity=_get_float_env("MIN_SIMILARITY", 0.30),
        min_rerank_score=_get_float_env("MIN_RERANK_SCORE", -2.0),
        llm_overall_timeout_seconds=_get_int_env("LLM_OVERALL_TIMEOUT_SECONDS", 120),
        max_history_turns=_get_int_env("MAX_HISTORY_TURNS", 6),
        summary_batch_chars=_get_int_env("SUMMARY_BATCH_CHARS", 6000),
        max_file_size_mb=_get_int_env("MAX_FILE_SIZE_MB", 20),
        upload_dir=_resolve_path(os.getenv("UPLOAD_DIR", "data/uploads")),
        chroma_db_dir=_resolve_path(os.getenv("CHROMA_DB_DIR", "data/chroma_db")),
        # Keep the existing collection name so previously indexed vectors stay usable.
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "solar_documents").strip(),
        bm25_index_path=_resolve_path(os.getenv("BM25_INDEX_PATH", "data/bm25_index.json")),
        backend_url=os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip(),
    )


settings = load_settings()
