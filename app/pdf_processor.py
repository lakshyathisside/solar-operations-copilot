"""PDF validation and text extraction module using PyPDF.

Handles file validation (extension, size, PDF signature), SHA-256 content
hashing for duplicate detection, and page-by-page text extraction while
preserving page numbers for accurate RAG source citations.
"""

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFProcessingError(Exception):
    """Raised when an uploaded file fails PDF validation or text extraction."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class PageContent:
    """Text extracted from a single PDF page (1-indexed page number)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Structured result of extracting text and metadata from a PDF."""

    document_id: str
    filename: str
    file_hash: str
    total_pages: int
    pages: list[PageContent]


def sanitize_filename(filename: str) -> str:
    """Return a safe basename without directory components."""
    base_name = Path(filename).name.strip()
    if not base_name:
        return "document.pdf"
    # Replace characters that can cause filesystem issues while keeping readability.
    return re.sub(r"[^A-Za-z0-9._-]", "_", base_name)


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute a SHA-256 hash of the PDF bytes for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def _check_size(file_bytes: bytes, max_size_bytes: int) -> None:
    """Reject empty files and files over the configured limit."""
    if not file_bytes:
        raise PDFProcessingError("Uploaded file is empty.", status_code=400)
    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise PDFProcessingError(
            f"File exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
        )


def validate_pdf_upload(filename: str, file_bytes: bytes, max_size_bytes: int) -> None:
    """Validate uploaded filename, size, and PDF magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Invalid file type. Only .pdf files are supported.", status_code=400)

    _check_size(file_bytes, max_size_bytes)

    # Check the PDF magic bytes (%PDF-) to catch non-PDF files renamed to .pdf.
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFProcessingError(
            "Invalid PDF content. The file does not have a valid PDF header.",
            status_code=400,
        )


def _clean_page_text(raw_text: str) -> str:
    """Normalize excessive whitespace while keeping line structure intact."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines)


def extract_text_from_pdf(filename: str, file_bytes: bytes) -> ExtractedDocument:
    """Extract non-empty page text and metadata from PDF bytes using PyPDF."""
    safe_name = sanitize_filename(filename)
    file_hash = compute_file_hash(file_bytes)
    document_id = file_hash[:16]

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except PdfReadError as exc:
        raise PDFProcessingError(
            f"Could not read '{safe_name}'. The PDF may be corrupted or malformed.",
            status_code=400,
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(
            f"Unexpected error while opening '{safe_name}': {exc}",
            status_code=400,
        ) from exc

    if reader.is_encrypted:
        # Attempt decryption with an empty password (common for permission-locked PDFs).
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFProcessingError(
                    f"'{safe_name}' is password-protected and cannot be processed.",
                    status_code=400,
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                f"'{safe_name}' is encrypted and could not be decrypted.",
                status_code=400,
            ) from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise PDFProcessingError(f"'{safe_name}' contains zero pages.", status_code=400)

    extracted_pages: list[PageContent] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        cleaned = _clean_page_text(raw_text)
        if cleaned:
            extracted_pages.append(PageContent(page_number=page_number, text=cleaned))

    if not extracted_pages:
        raise PDFProcessingError(
            f"No extractable text was found in '{safe_name}'. "
            "If this is a scanned image PDF, OCR is required before uploading.",
            status_code=400,
        )

    return ExtractedDocument(
        document_id=document_id,
        filename=safe_name,
        file_hash=file_hash,
        total_pages=total_pages,
        pages=extracted_pages,
    )


def extract_text_from_plaintext(filename: str, file_bytes: bytes) -> ExtractedDocument:
    """Extract UTF-8 text from a TXT or Markdown file.

    Plain text has no real pages. The file is split into logical pages of about
    2,000 characters so citations can still point at a stable location.
    """
    safe_name = sanitize_filename(filename)
    file_hash = compute_file_hash(file_bytes)
    document_id = file_hash[:16]

    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PDFProcessingError(
            f"'{safe_name}' is not valid UTF-8 text.",
            status_code=400,
        ) from exc

    text = text.replace("\x00", "").strip()
    if not text:
        raise PDFProcessingError(f"'{safe_name}' does not contain any text.", status_code=400)

    page_size = 2000
    pages: list[PageContent] = []
    for offset in range(0, len(text), page_size):
        piece = text[offset : offset + page_size].strip()
        if piece:
            pages.append(PageContent(page_number=len(pages) + 1, text=piece))

    return ExtractedDocument(
        document_id=document_id,
        filename=safe_name,
        file_hash=file_hash,
        total_pages=len(pages),
        pages=pages,
    )


def prepare_document(filename: str, file_bytes: bytes, max_size_bytes: int) -> ExtractedDocument:
    """Validate an upload and extract text from PDF, TXT, or Markdown."""
    extension = Path(filename or "").suffix.lower()
    if extension == ".pdf":
        validate_pdf_upload(filename=filename, file_bytes=file_bytes, max_size_bytes=max_size_bytes)
        return extract_text_from_pdf(filename=filename, file_bytes=file_bytes)
    if extension in {".txt", ".md", ".markdown"}:
        _check_size(file_bytes, max_size_bytes)
        return extract_text_from_plaintext(filename=filename, file_bytes=file_bytes)
    raise PDFProcessingError(
        "Unsupported file type. Upload a PDF, TXT, or Markdown file. "
        "Scanned image-only PDFs are not supported in this version.",
        status_code=400,
    )


def save_uploaded_pdf(file_bytes: bytes, filename: str, upload_dir: Path, document_id: str) -> Path:
    """Persist the uploaded PDF bytes to disk with a collision-safe filename."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    destination = upload_dir / f"{document_id}_{safe_name}"
    destination.write_bytes(file_bytes)
    return destination
