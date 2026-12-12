"""Embedding generation module using Sentence Transformers.

Both document chunks (during ingestion) and user questions (during retrieval)
MUST use the exact same embedding model so their vectors live in the same
semantic vector space.
"""

from functools import lru_cache
from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingService:
    """Wrapper around SentenceTransformer for consistent vector generation."""

    def __init__(self, model_name: str = settings.embedding_model_name) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True once the SentenceTransformer weights are loaded in memory."""
        return self._model is not None

    def _get_model(self) -> SentenceTransformer:
        """Lazy-load the model once, checking local Hugging Face cache first."""
        if self._model is None:
            try:
                # Prefer already-cached local weights so offline restarts stay fast.
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Convert a list of text strings into L2-normalized embedding vectors."""
        if not texts:
            return []

        model = self._get_model()
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Convert a single user question into an embedding vector."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty.")
        return self.embed_texts([cleaned])[0]


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return the shared singleton EmbeddingService instance."""
    return EmbeddingService(model_name=settings.embedding_model_name)
