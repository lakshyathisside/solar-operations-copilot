# AI-Powered Solar Operations Copilot

A Retrieval-Augmented Generation (RAG) document assistant built for solar installation and operations teams. Upload solar panel manuals, inverter datasheets, battery warranty PDFs, and installation guides, then ask natural-language questions and receive grounded answers from Anthropic Claude with exact document and page citations.

---

## Project Overview

Solar field engineers, estimators, and operations staff frequently look up technical limits—such as open-circuit voltage ($V_{oc}$), MPPT input ranges, roof mounting clearances, torque specs, fault codes, and warranty exclusions—across dozens of vendor PDFs.

**AI-Powered Solar Operations Copilot** solves this by indexing uploaded PDFs into a persistent local vector database (**ChromaDB**) using **Sentence Transformers (`all-MiniLM-L6-v2`)**, retrieving only the most relevant excerpts for a question, and instructing **Claude** to answer strictly from those retrieved excerpts with `[filename, Page X]` references.

---

## Problem Statement

- **Scattered documentation:** Critical installation and warranty parameters live across long, multi-page manufacturer PDFs.
- **Generic LLM risk:** Asking a standalone LLM about specific hardware specs or warranty terms leads to hallucinated numbers or outdated specs.
- **Need for traceability:** Operations teams must verify every answer against the source manual and page number.

---

## Features

- **Validated PDF Ingestion (`POST /upload`)**
  - Validates `.pdf` extension, non-empty content, max file size (`MAX_FILE_SIZE_MB`), and `%PDF-` magic header.
  - Handles corrupted, encrypted, zero-page, and scanned image-only PDFs with clear HTTP error messages.
  - Computes a SHA-256 content hash (`document_id = sha256[:16]`) to skip duplicate uploads cleanly.
- **Metadata-Preserving Chunking**
  - Extracts text page by page with `pypdf` and splits into overlapping chunks (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`).
  - Preserves `document_id`, `filename`, `file_hash`, `page_number`, `total_pages`, and `chunk_index` on every chunk.
- **Consistent Embeddings & Persistent Semantic Search**
  - Uses `all-MiniLM-L6-v2` (384-dimensional L2-normalized vectors) for both document chunks and user questions.
  - Stores vectors, text, and metadata in ChromaDB `PersistentClient` (`data/chroma_db/`) with cosine similarity (`hnsw:space: cosine`).
- **Context-Grounded Claude Answers (`POST /ask`)**
  - Sends top-$k$ retrieved chunks (configurable via request/UI slider) and a strict grounding system prompt to Claude (`temperature=0.0`).
  - Refuses to guess when information is missing from the uploaded documents.
  - Returns explicit source references with filename, page number, similarity score, and chunk excerpt.
- **Document Management (`GET /documents`, `DELETE /documents/{document_id}`)**
  - Lists indexed PDFs and chunk counts directly from ChromaDB.
  - Deletes a document's chunks from ChromaDB and removes its stored PDF from `data/uploads/`.
- **Streamlit Web Interface (`frontend/ui.py`)**
  - Sidebar for multi-PDF uploads, uploaded document list with delete buttons, Top-$K$ slider, and backend health indicator.
  - Interactive chat view with expandable source references and a **New Conversation** reset button.

---

## Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.13 | Core runtime |
| Backend API | FastAPI + Uvicorn | REST API, OpenAPI/Swagger UI, lifespan startup |
| Validation | Pydantic v2 | Request/response schemas and input validation |
| PDF Parsing | PyPDF (`pypdf`) | Page-by-page text extraction |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | 384-dim semantic vector generation |
| Vector Store | ChromaDB (`PersistentClient`) | Persistent vector storage and cosine similarity search |
| LLM | Google Gemini / Groq / Claude | Configurable via `LLM_PROVIDER` (`gemini` or `groq` free tiers, or `claude`) |
| Frontend | Streamlit | Portfolio-ready interactive chat & upload UI |
| Config | `python-dotenv` | `.env` environment variable management |

---

## Architecture Diagram

```text
+-------------------------------------------------------------------+
|                   Streamlit Frontend (frontend/ui.py)              |
|  - Sidebar: Upload PDFs, Document List + Delete, Top-K Slider     |
|  - Main: Chat UI, Expandable Source Citations, New Conversation   |
+---------------------------------+---------------------------------+
                                  | HTTP / JSON (requests)
                                  v
+-------------------------------------------------------------------+
|                     FastAPI Backend (app/main.py)                  |
|  GET /health | POST /upload | POST /ask | GET /documents | DELETE |
|  Schemas validated via Pydantic (app/schemas.py)                  |
+---------+-----------------------------------------------+---------+
          |                                               |
          | Ingestion Pipeline                            | Query Pipeline
          v                                               v
+-----------------------------+               +-----------------------------+
| 1. app/pdf_processor.py     |               | 5. app/rag_pipeline.py      |
|    Validate & extract pages |               |    Embed query (same model) |
| 2. app/text_chunker.py      |               |    Top-K search in ChromaDB |
|    Split w/ size + overlap  |               |    Strict grounded prompt   |
| 3. app/embeddings.py        |               +--------------+--------------+
|    all-MiniLM-L6-v2 vectors |                              |
+--------------+--------------+                              v
               |                               +----------------------------+
               v                               |   Anthropic Claude API     |
+-----------------------------+                |   (temperature=0.0)        |
| 4. app/vector_store.py      |                +----------------------------+
|    ChromaDB PersistentClient|
|    data/chroma_db/          |
|    PDFs in data/uploads/    |
+-----------------------------+
```

---

## Project Structure

```text
solar-operations-copilot/
├── app/
│   ├── __init__.py
│   ├── config.py            # Environment settings & path resolution
│   ├── schemas.py           # Pydantic request/response models
│   ├── pdf_processor.py     # PDF validation, SHA-256 hashing, PyPDF extraction
│   ├── text_chunker.py      # Natural-boundary chunking with overlap & metadata
│   ├── embeddings.py        # Singleton SentenceTransformer('all-MiniLM-L6-v2')
│   ├── vector_store.py      # Persistent ChromaDB operations
│   ├── rag_pipeline.py      # Retrieval + Claude prompt orchestration
│   └── main.py              # FastAPI app, lifespan warmup, 5 REST endpoints
├── frontend/
│   └── ui.py                # Streamlit chat & document management interface
├── scripts/
│   ├── generate_sample_pdfs.py  # Generates 3 sample solar PDFs using stdlib
│   └── verify_e2e.py            # End-to-end backend & restart persistence test
├── sample_docs/             # Generated sample solar manuals & warranty PDFs
├── data/
│   ├── uploads/             # Stored PDF binaries
│   └── chroma_db/           # Persistent ChromaDB index
├── .env.example             # Environment variable template
├── .gitignore
├── requirements.txt
├── README.md
└── INTERVIEW_PREPARATION.md
```

---

## Complete RAG Workflow

1. **Upload & Validate (`POST /upload`)**: `validate_pdf_upload()` verifies `.pdf` extension, non-empty size, max size, and `%PDF-` header. A SHA-256 hash produces `document_id`. If already in ChromaDB, indexing is skipped cleanly.
2. **Extract (`app/pdf_processor.py`)**: `extract_text_from_pdf()` reads pages 1..$N$ with `PdfReader`, cleaning whitespace while keeping page numbers intact.
3. **Chunk (`app/text_chunker.py`)**: `chunk_document()` splits each page into overlapping chunks (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`) preferring paragraph/sentence/space boundaries.
4. **Embed & Store (`app/embeddings.py`, `app/vector_store.py`)**: `EmbeddingService.embed_texts()` encodes chunks into 384-dim L2-normalized vectors. `VectorStore.add_document_chunks()` stores IDs, vectors, chunk text, and metadata in ChromaDB, and the original PDF is saved to `data/uploads/`.
5. **Query & Retrieve (`POST /ask` -> `app/rag_pipeline.py`)**: `EmbeddingService.embed_query()` embeds the user question with the same `all-MiniLM-L6-v2` model. `VectorStore.similarity_search()` finds the top-$k$ chunks by cosine similarity.
6. **Generate Grounded Answer**: `RAGPipeline.answer_question()` formats the retrieved excerpts with `[Excerpt N | File: ... | Page: ... | Similarity: ...]` and sends them to Claude with `SYSTEM_PROMPT` and `temperature=0.0`. The API returns Claude's answer alongside `sources`.

---

## Installation & Environment Setup

### 1. Create and activate a virtual environment

```powershell
cd solar-operations-copilot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Choose either free-tier provider (no credit card required) or Anthropic Claude:

- **Option A — Google Gemini Free Tier (Default):**
  1. Create a free API key at `https://aistudio.google.com/apikey`.
  2. Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env` (default model: `gemini-3.8-flash`).
- **Option B — Groq Free Tier:**
  1. Create a free API key at `https://console.groq.com/keys`.
  2. Set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...` in `.env` (default model: `openai/gpt-oss-20b`).
- **Option C — Anthropic Claude:**
  1. Set `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY=sk-ant-...` in `.env`.

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
ANTHROPIC_API_KEY=your_anthropic_api_key_here
CLAUDE_MODEL=claude-sonnet-4-20250514
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
CHUNK_SIZE=800
CHUNK_OVERLAP=150
TOP_K_RESULTS=4
MAX_FILE_SIZE_MB=20
UPLOAD_DIR=data/uploads
CHROMA_DB_DIR=data/chroma_db
CHROMA_COLLECTION_NAME=solar_documents
BACKEND_URL=http://127.0.0.1:8000
```

---

## Running the Application

### Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

### Start the Streamlit Frontend (in a second terminal)

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/ui.py
```

- Streamlit UI: `http://localhost:8501`

---

## API Endpoint Documentation

### 1. `GET /health`
Checks service readiness, loaded embedding model, API key configuration status, and indexed counts.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "embedding_model": "all-MiniLM-L6-v2",
  "embedding_model_loaded": true,
  "llm_provider": "gemini",
  "llm_model": "gemini-3.8-flash",
  "api_key_configured": true,
  "indexed_documents": 3,
  "indexed_chunks": 9
}
```

### 2. `POST /upload`
Uploads a PDF (`multipart/form-data` field `file`), validates it, extracts text, chunks, embeds, and stores it persistently.

- **Status Codes:**
  - `201 Created` — newly indexed document
  - `200 OK` — duplicate PDF detected (`already_indexed: true`)
  - `400 Bad Request` — non-PDF, spoofed header, encrypted, corrupted, or empty/image-only PDF
  - `413 Content Too Large` — exceeds `MAX_FILE_SIZE_MB`

**Response (`201 Created`):**
```json
{
  "document_id": "b688de14e672f842",
  "filename": "SunPeak_450W_Solar_Panel_Manual.pdf",
  "total_pages": 3,
  "extracted_pages": 3,
  "chunks_created": 4,
  "already_indexed": false,
  "message": "Successfully indexed 'SunPeak_450W_Solar_Panel_Manual.pdf' into 4 chunks."
}
```

### 3. `POST /ask`
Runs semantic search and asks Claude to answer strictly from the retrieved chunks.

**Request:**
```json
{
  "question": "What is the open-circuit voltage (Voc) and linear power warranty of the SunPeak 450W panel?",
  "top_k": 4
}
```

**Status Codes:** `200 OK`, `400 Bad Request`, `401 Unauthorized` (invalid Claude API key), `422 Unprocessable Entity` (invalid payload), `429 Too Many Requests`, `502 Bad Gateway`, `503 Service Unavailable` (missing API key).

**Response (`200 OK`):**
```json
{
  "question": "What is the open-circuit voltage (Voc) and linear power warranty of the SunPeak 450W panel?",
  "answer": "The Open-Circuit Voltage (Voc) is 49.5 V [SunPeak_450W_Solar_Panel_Manual.pdf, Page 1], and the Linear Power Output Warranty is 25 years [SunPeak_450W_Solar_Panel_Manual.pdf, Page 3].",
  "model_used": "claude-sonnet-4-20250514",
  "sources": [
    {
      "document_id": "b688de14e672f842",
      "filename": "SunPeak_450W_Solar_Panel_Manual.pdf",
      "page_number": 1,
      "similarity_score": 0.6124,
      "excerpt": "SUNPEAK SP-450M MONOCRYSTALLINE SOLAR MODULE..."
    }
  ]
}
```

### 4. `GET /documents`
Lists all uploaded documents stored in ChromaDB.

### 5. `DELETE /documents/{document_id}`
Deletes all chunks for `document_id` from ChromaDB and deletes its PDF from `data/uploads/`. Returns `404 Not Found` if `document_id` does not exist.

---

## Testing Instructions & Sample Questions

### Sample Solar Documents Included
Run `python scripts/generate_sample_pdfs.py` (already generated in `sample_docs/`):
1. `sample_docs/SunPeak_450W_Solar_Panel_Manual.pdf` (3 pages)
2. `sample_docs/VoltGrid_10kW_Hybrid_Inverter_Manual.pdf` (3 pages)
3. `sample_docs/LFP_15kWh_Battery_Warranty_and_Safety.pdf` (2 pages)

If you also want real-world public solar PDFs for testing, you can download public equipment datasheets or NREL technical guides (e.g., NREL PV installation guides from `https://www.nrel.gov` or manufacturer spec sheets from Enphase, SMA, Canadian Solar, or Qcells).

### Automated Backend Verification
```powershell
.\.venv\Scripts\python.exe scripts\verify_e2e.py
```

### Manual 9-Scenario Test Matrix

| # | Scenario | Action / Sample Question | Expected Behavior |
| :- | :--- | :--- | :--- |
| 1 | Upload valid PDF | Upload `SunPeak_450W_Solar_Panel_Manual.pdf` | HTTP `201`, 3 pages, 4 chunks, appears in sidebar list |
| 2 | Upload invalid file | Upload a `.txt` file or `.txt` renamed to `.pdf` | HTTP `400` with clear validation error message |
| 3 | Answer exists in PDF | *"What is the Voc and mounting bolt torque for the SunPeak 450W panel?"* | Grounded answer (`49.5 V`, `16 to 20 N-m`) citing Page 1 & Page 2 |
| 4 | Answer NOT in PDF | *"What is the wind tunnel speed rating for a Mars rover solar array?"* | Explicitly states the information could not be found in uploaded docs |
| 5 | Multi-chunk / multi-doc | *"Compare the inverter MPPT voltage range and the battery 10-year throughput warranty."* | Retrieves chunks from both Inverter and Battery PDFs and cites both |
| 6 | Multiple documents | Upload all 3 PDFs in `sample_docs/` | All 3 appear in `GET /documents`; re-uploading skips duplicates |
| 7 | Restart persistence | Stop and restart `uvicorn` and `streamlit` | `GET /documents` still lists all uploaded PDFs and `/ask` works |
| 8 | Delete document | Click delete (or call `DELETE /documents/{id}`) | Document disappears from list and its chunks are removed from ChromaDB |
| 9 | Missing / invalid API key | Remove `ANTHROPIC_API_KEY` or set an invalid key in `.env` | `/ask` returns HTTP `503` (missing) or `401` (invalid) with clear UI error |

---

## Limitations

- **Text-based PDFs only:** `pypdf` cannot read scanned image-only PDFs without an OCR step (e.g., Tesseract).
- **Character-based chunking:** `CHUNK_SIZE` counts characters rather than exact LLM tokens, and tables across PDF columns can lose visual layout.
- **Single-tenant local storage:** Local ChromaDB (`PersistentClient`) has no user authentication or per-tenant isolation.
- **No conversation memory passed to Claude:** Each `/ask` call is stateless (it searches the knowledge base independently; the UI keeps display history).
- **Dense-only retrieval:** Pure vector search can miss exact alphanumeric part numbers or fault codes (e.g., `E04`) compared to hybrid BM25 + vector search.

---

## Future Improvements

1. Add **OCR fallback** (`pypdfium2` + `tesseract`) for scanned field inspection PDFs.
2. Add **hybrid search** (BM25 keyword matching + dense cosine retrieval) and **cross-encoder reranking**.
3. Support **streaming responses** from Claude via Server-Sent Events (SSE) for faster perceived latency.
4. Add **document-level filtering** (`where={"filename": ...}`) in `/ask` and the Streamlit sidebar.
5. Add **authentication, rate limiting, and Docker Compose** deployment with a dedicated vector database service.
