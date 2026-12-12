"""Persistent ChromaDB vector store for document chunks and semantic search.

Uses ChromaDB's PersistentClient so embeddings, chunk text, and metadata
survive application restarts without re-uploading PDFs.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import chromadb

from app.config import settings
from app.text_chunker import TextChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """A document chunk returned by semantic similarity search."""

    chunk_id: str
    text: str
    document_id: str
    filename: str
    page_number: int
    similarity_score: float
    chunk_index: int = 0


@dataclass(frozen=True)
class StoredDocumentSummary:
    """Aggregated metadata for one uploaded PDF stored in ChromaDB."""

    document_id: str
    filename: str
    total_pages: int
    chunk_count: int
    uploaded_at: str


class VectorStore:
    """Manages ChromaDB persistence, deduplication, search, and deletion."""

    def __init__(
        self,
        persist_dir: Path = settings.chroma_db_dir,
        collection_name: str = settings.chroma_collection_name,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        # Use cosine distance so similarity = 1 - distance for normalized embeddings.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def document_exists(self, document_id: str) -> bool:
        """Check whether chunks for this document_id are already indexed."""
        result = self._collection.get(
            where={"document_id": document_id},
            limit=1,
            include=[],
        )
        return len(result.get("ids", [])) > 0

    def add_document_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> tuple[int, bool]:
        """Store chunks and embeddings in ChromaDB, skipping duplicates.

        Returns:
            (chunks_stored_count, already_indexed_flag)
        """
        if not chunks:
            raise ValueError("Cannot store an empty chunk list.")
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        document_id = str(chunks[0].metadata["document_id"])
        if self.document_exists(document_id):
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            return len(existing.get("ids", [])), True

        uploaded_at = datetime.now(timezone.utc).isoformat()
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadata = dict(chunk.metadata)
            metadata["uploaded_at"] = uploaded_at
            metadatas.append(metadata)

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(ids), False

    def export_records(self) -> list[dict[str, str | int]]:
        """Return every stored chunk as a plain dict (used to sync the BM25 index)."""
        if self._collection.count() == 0:
            return []

        raw = self._collection.get(include=["documents", "metadatas"])
        records: list[dict[str, str | int]] = []
        for chunk_id, text, meta in zip(
            raw.get("ids", []),
            raw.get("documents", []),
            raw.get("metadatas", []),
        ):
            meta = meta or {}
            records.append(
                {
                    "chunk_id": chunk_id,
                    "text": text or "",
                    "document_id": str(meta.get("document_id", "")),
                    "filename": str(meta.get("filename", "unknown")),
                    "page_number": int(meta.get("page_number", 0)),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                }
            )
        return records

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = settings.top_k_results,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Find the top_k most semantically similar chunks in ChromaDB."""
        where = None
        if document_ids:
            where = {"document_id": {"$in": list(document_ids)}}
            matched = self._collection.get(where=where, include=[])
            available = len(matched.get("ids", []))
        else:
            available = self._collection.count()

        if available == 0:
            return []

        effective_k = min(top_k, available)
        query_kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": effective_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where
        results = self._collection.query(**query_kwargs)

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance.
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "unknown.pdf")),
                    page_number=int(meta.get("page_number", 0)),
                    similarity_score=round(similarity, 4),
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )

        return retrieved

    def list_documents(self) -> list[StoredDocumentSummary]:
        """Return a summary list of all distinct PDFs currently indexed."""
        if self._collection.count() == 0:
            return []

        records = self._collection.get(include=["metadatas"])
        metadatas = records.get("metadatas", [])

        docs_by_id: dict[str, dict[str, str | int]] = {}
        for meta in metadatas:
            if not meta:
                continue
            doc_id = str(meta.get("document_id", ""))
            if not doc_id:
                continue

            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "document_id": doc_id,
                    "filename": str(meta.get("filename", "unknown.pdf")),
                    "total_pages": int(meta.get("total_pages", 0)),
                    "chunk_count": 0,
                    "uploaded_at": str(meta.get("uploaded_at", "")),
                }
            docs_by_id[doc_id]["chunk_count"] = int(docs_by_id[doc_id]["chunk_count"]) + 1

        summaries = [
            StoredDocumentSummary(
                document_id=str(item["document_id"]),
                filename=str(item["filename"]),
                total_pages=int(item["total_pages"]),
                chunk_count=int(item["chunk_count"]),
                uploaded_at=str(item["uploaded_at"]),
            )
            for item in docs_by_id.values()
        ]
        summaries.sort(key=lambda d: d.uploaded_at, reverse=True)
        return summaries

    def delete_document(self, document_id: str, upload_dir: Path | None = None) -> int:
        """Delete all chunks for a document_id (and its saved PDF if upload_dir is given).

        Returns:
            Number of deleted chunks (0 if document_id was not found).
        """
        existing = self._collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        existing_ids = existing.get("ids", [])
        if not existing_ids:
            return 0

        self._collection.delete(where={"document_id": document_id})

        if upload_dir is not None and upload_dir.exists():
            for pdf_file in upload_dir.glob(f"{document_id}_*"):
                if pdf_file.is_file():
                    pdf_file.unlink(missing_ok=True)

        return len(existing_ids)

    def total_chunks(self) -> int:
        """Return the total number of indexed chunks in the collection."""
        return self._collection.count()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return the shared singleton VectorStore instance."""
    return VectorStore(
        persist_dir=settings.chroma_db_dir,
        collection_name=settings.chroma_collection_name,
    )
