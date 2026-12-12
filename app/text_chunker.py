"""Text chunking module with configurable size, overlap, and metadata tracking.

Why chunking is necessary:
1. Embedding models work best on focused passages (a few sentences or paragraphs).
   Embedding an entire manual into one vector dilutes specific technical details.
2. LLMs have context limits and higher latency/cost with huge prompts. Retrieving
   only the top-k relevant chunks keeps prompts fast, accurate, and grounded.
3. Chunk overlap preserves continuity when an important specification or sentence
   sits near the boundary between two consecutive chunks.
"""

from dataclasses import dataclass

from app.pdf_processor import ExtractedDocument


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk paired with source metadata for ChromaDB storage."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Prefer splitting on natural boundaries (paragraph, newline, sentence, space)."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_acceptable = max(1, len(window) // 2)

    for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
        idx = window.rfind(separator)
        if idx >= min_acceptable:
            # Include sentence punctuation when splitting on ". ", "? ", "! ".
            offset = len(separator) if separator in (". ", "? ", "! ") else 0
            return start + idx + offset

    return max_end


def split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a block of text into overlapping segments of up to `chunk_size` chars."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        max_end = min(start + chunk_size, text_length)
        end = _find_split_point(cleaned, start, max_end)
        if end <= start:
            end = max_end

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Step backward by `chunk_overlap` to keep boundary context,
        # while guaranteeing forward progress by at least 1 character.
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_document(
    document: ExtractedDocument,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Convert an ExtractedDocument into metadata-rich TextChunk objects.

    Chunking is performed per page so every chunk retains an exact `page_number`
    for reliable source citations in the API and UI.
    """
    all_chunks: list[TextChunk] = []
    global_index = 0

    for page in document.pages:
        page_chunks = split_text_with_overlap(
            text=page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_text in page_chunks:
            chunk_id = f"{document.document_id}_p{page.page_number}_c{global_index}"
            metadata: dict[str, str | int] = {
                "document_id": document.document_id,
                "filename": document.filename,
                "file_hash": document.file_hash,
                "page_number": page.page_number,
                "total_pages": document.total_pages,
                "chunk_index": global_index,
            }
            all_chunks.append(TextChunk(chunk_id=chunk_id, text=chunk_text, metadata=metadata))
            global_index += 1

    return all_chunks
