# AI-Powered Solar Operations Copilot

A hybrid multi-LLM Retrieval-Augmented Generation (RAG) document assistant for solar installation and operations teams. Upload solar panel manuals, inverter specifications, and battery warranty PDFs, then ask grounded technical questions with document and page-level citations across cloud (**Groq**, **Google Gemini**) and local (**Ollama**) LLMs.

---

## Project Overview

Solar engineering and field operations teams regularly look up electrical limits, mounting clearances, torque values, fault codes, and warranty terms across multi-page manufacturer PDFs. **Solar Operations Copilot** indexes those PDFs locally into ChromaDB using Sentence Transformers, retrieves the most relevant excerpts for each query, and generates context-grounded answers with explicit `[filename, Page N]` citations—supporting automatic multi-provider fallback, manual provider selection, response latency tracking, document summarization, and a backend-enforced Local-Only Privacy Mode.

## Business Problem

- **Fragmented technical documentation:** Critical installation parameters are buried across separate vendor manuals and warranty sheets.
- **Unreliable generic AI answers:** Standalone LLM queries can invent electrical specs or warranty durations without source verification.
- **Cloud reliability and privacy constraints:** Free-tier cloud APIs experience rate limits or transient outages, and sensitive project PDFs sometimes cannot leave the local machine.

## Proposed Solution

1. **Local Ingestion & Vector Storage:** Extract PDF pages with `pypdf`, split into overlapping chunks with metadata, embed with `all-MiniLM-L6-v2`, and store persistently in local ChromaDB.
2. **Hybrid Multi-LLM Routing (`Auto`):** Use **Groq** (`openai/gpt-oss-20b`) as primary, **Google Gemini** (`gemini-3.5-flash-lite`) as secondary, and **Ollama** (`qwen2.5:3b`) as local offline fallback.
3. **Manual Selection & Local-Only Privacy Mode:** Allow explicit provider selection (`Auto`, `Groq`, `Gemini`, `Ollama (Local)`) and enforce a backend privacy lock that blocks external cloud calls when enabled.
4. **Latency & Grounding Transparency:** Track retrieval, generation, and total response time in seconds alongside fallback status and expandable source excerpts.

---

## Implemented Features

- **PDF Upload & Validation (`POST /upload`)**: Validates `.pdf` extension, non-empty content, max size (`MAX_FILE_SIZE_MB`), and `%PDF-` header; extracts page-indexed text via `pypdf`; deduplicates by SHA-256 hash (`document_id`).
- **Chunking & Embeddings**: Splits pages at natural boundaries (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`) and generates 384-dimensional L2-normalized embeddings with `SentenceTransformer("all-MiniLM-L6-v2")`.
- **Persistent Vector Store (`GET /documents`, `DELETE /documents/{document_id}`)**: Stores chunks, vectors, and metadata persistently in ChromaDB (`data/chroma_db/`) and binaries in `data/uploads/`.
- **Hybrid Multi-LLM RAG (`POST /ask`)**:
  - **Auto Mode:** `Groq -> Gemini -> Ollama` with configurable timeouts, bounded retries on transient failures (`5xx`, timeouts, connection errors), immediate failover on `429` / `401` / `404` / unconfigured keys, and no fallback on invalid user input or valid unanswerable-question responses.
  - **Manual Selection:** `Groq`, `Gemini`, or `Ollama (Local)` runs only the chosen provider and reports clear errors on failure without silently switching.
  - **Local-Only Privacy Mode:** Enforced in both the Streamlit UI and FastAPI backend (`CLOUD_BLOCKED` guard + `HTTP 403` on explicit cloud provider requests).
- **Response Latency Tracking**: Measures and displays `total_time_seconds`, `retrieval_time_seconds`, `generation_time_seconds`, provider/model used, and fallback status.
- **Document Summarization (`POST /summarize`)**: Generates grounded `Short summary`, `Detailed summary`, or `Key takeaways` for uploaded PDFs (using chunk-wise batching for longer documents) while respecting provider selection and Local-Only Privacy Mode.

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| Language | Python 3.13 | Application runtime |
| Backend API | FastAPI + Uvicorn | REST endpoints, OpenAPI docs, lifespan warmup |
| Validation | Pydantic v2 | Request/response schemas and validation |
| PDF Parsing | PyPDF (`pypdf`) | Page-by-page text extraction |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Local 384-dim text embeddings |
| Vector Store | ChromaDB (`PersistentClient`) | Persistent local vector storage & cosine search |
| Cloud LLMs | Groq API, Google Gemini REST API | Primary & secondary free-tier cloud generation |
| Local LLM | Ollama (`qwen2.5:3b`) | Local GPU/CPU generation & privacy fallback |
| Frontend | Streamlit | Interactive chat, provider/privacy controls, summarization |
| Config | `python-dotenv` | Environment variable management |

---

## Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Frontend (frontend/ui.py)"] -->|HTTP JSON| API["FastAPI Backend (app/main.py)"]

    subgraph Ingestion["Document Ingestion"]
        API -->|/upload| PDF["PDF Processor (app/pdf_processor.py)"]
        PDF --> CHUNK["Text Chunker (app/text_chunker.py)"]
        CHUNK --> EMB["SentenceTransformer all-MiniLM-L6-v2 (app/embeddings.py)"]
        EMB --> CHROMA["ChromaDB PersistentClient (data/chroma_db)"]
    end

    subgraph Query["RAG & Multi-LLM Pipeline"]
        API -->|/ask & /summarize| RAG["RAG Pipeline (app/rag_pipeline.py)"]
        RAG -->|Embed Query & Search| CHROMA
        RAG --> PROV["LLM Providers (app/llm_providers.py)"]
        PROV -->|1. Primary| GROQ["Groq API"]
        PROV -->|2. Secondary| GEM["Google Gemini API"]
        PROV -->|3. Local / Privacy Fallback| OLL["Ollama HTTP API (127.0.0.1:11434)"]
    end
```

---

## Core Workflows

### Document Ingestion Workflow
1. User uploads a PDF in Streamlit or `POST /upload`.
2. `validate_pdf_upload()` verifies `.pdf` extension, size limit, and `%PDF-` magic header.
3. SHA-256 hash generates `document_id`; duplicates already in ChromaDB are skipped (`HTTP 200`, `already_indexed=true`).
4. `extract_text_from_pdf()` extracts cleaned page text (`page_number` 1..N).
5. `chunk_document()` splits each page into overlapping chunks while preserving `document_id`, `filename`, `page_number`, and `chunk_index`.
6. `EmbeddingService.embed_texts()` encodes chunks and `VectorStore.add_document_chunks()` saves them to ChromaDB while saving the PDF to `data/uploads/`.

### RAG Question-Answering Workflow
1. `POST /ask` validates `AskRequest` (`question`, `top_k`, `provider`, `local_only`).
2. `EmbeddingService.embed_query()` embeds the question using `all-MiniLM-L6-v2` and `VectorStore.similarity_search()` retrieves top-$k$ chunks (`retrieval_time_seconds`).
3. Retrieved excerpts are wrapped inside `<untrusted_document_excerpts>` tags with strict grounding instructions (`SYSTEM_PROMPT`).
4. The selected provider generates an answer (`generation_time_seconds`).
5. `validate_citations()` removes any fabricated `[filename, Page N]` citations not matching retrieved sources, and the API returns the answer, citations, provider/model metadata, fallback status, and latency breakdown.

### Multi-LLM Architecture & Automatic Fallback Workflow
- Provider transport logic is isolated in `app/llm_providers.py` (`call_groq`, `call_gemini`, `call_ollama`, `call_claude`).
- When **Auto** is active (`LLM_FALLBACK_ORDER=groq,gemini,ollama`):
  1. Unconfigured cloud providers (missing/placeholder key) are skipped with a recorded reason.
  2. Transient failures (timeouts, connection errors, HTTP `5xx`) retry up to `LLM_MAX_RETRIES` with short exponential backoff before failing over.
  3. Rate limits (`429`), invalid keys (`401`/`403`), or unavailable models (`404`) fail over immediately to the next provider.
  4. If a later provider succeeds, `fallback_triggered=true` and `fallback_reason` are returned to the UI.
  5. If all providers fail, an HTTP error is returned with API keys redacted.
- When a specific provider (`Groq`, `Gemini`, `Ollama (Local)`) is manually selected, only that provider is called; errors are returned directly without silent switching.

### Local-Only Privacy Workflow
- When **Local-Only Privacy Mode** is enabled (`local_only=true` in `/ask` or `/summarize`, or `LOCAL_ONLY_MODE=true` in `.env`):
  - The Streamlit UI locks provider selection to `Ollama (Local)` and warns against cloud transmission when disabled.
  - The FastAPI backend rejects explicit cloud provider requests with `HTTP 403`.
  - `CLOUD_BLOCKED` (`ContextVar`) enforces at `app/llm_providers.py` that no external Groq/Gemini/Claude HTTP call can execute.
  - All embeddings, ChromaDB queries, and Ollama LLM generation run locally on your machine. If Ollama is offline or missing the model, an error (`HTTP 503`) is returned instead of falling back to cloud providers.

---

## Setup & Startup Instructions

### 1. Prerequisites & Virtual Environment
```powershell
cd "C:\Users\laksh\OneDrive\Documents\solar-operations-copilot"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Install & Start Ollama (Local LLM)
1. Install Ollama (`winget install -e --id Ollama.Ollama` or download from `https://ollama.com`).
2. Pull the lightweight model selected for 4 GB VRAM laptops (`~1.9 GB`):
   ```powershell
   ollama pull qwen2.5:3b
   ```
3. Ensure the Ollama service is running (listens on `http://127.0.0.1:11434`):
   ```powershell
   ollama serve
   ```
   *(On Windows, the Ollama desktop/background service usually starts automatically after installation.)*

### 3. Environment Variables (`.env`)
Copy `.env.example` to `.env` if needed and configure your keys (keep `.env` excluded from Git via `.gitignore`):

```env
LLM_PROVIDER=auto
LLM_FALLBACK_ORDER=groq,gemini,ollama
LOCAL_ONLY_MODE=false
LLM_REQUEST_TIMEOUT_SECONDS=45
LLM_MAX_RETRIES=1

GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_NUM_GPU=-1
```

### 4. Exact Startup Commands

**Terminal 1 — FastAPI Backend:**
```powershell
cd "C:\Users\laksh\OneDrive\Documents\solar-operations-copilot"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger UI: `http://127.0.0.1:8000/docs`

**Terminal 2 — Streamlit Frontend:**
```powershell
cd "C:\Users\laksh\OneDrive\Documents\solar-operations-copilot"
.\.venv\Scripts\python.exe -m streamlit run frontend/ui.py
```
Web UI: `http://localhost:8501`

### 5. Run Verification Suite
```powershell
cd "C:\Users\laksh\OneDrive\Documents\solar-operations-copilot"
.\.venv\Scripts\python.exe scripts\verify_e2e.py
```

---

## Observed Individual Test Results

The following timings were measured during individual verification runs of `scripts/verify_e2e.py` on the local development machine (Ryzen 7 5800H, 13.86 GB RAM, RTX 3050 Ti 4 GB VRAM with Ollama running in automatic CPU fallback `num_gpu=0`). They are **individual test observations**, not comprehensive benchmarks:

- **Groq (`openai/gpt-oss-20b`):** `1.228s` total (`0.028s` document retrieval, `1.198s` LLM generation)
- **Ollama (`qwen2.5:3b`, local CPU fallback):** `11.705s` total (`0.014s` document retrieval, `11.689s` local generation)

---

## Known Limitations

- **Text-based PDFs only:** Scanned image-only PDFs without embedded text return `HTTP 400` because `pypdf` does not perform OCR.
- **Local hardware constraint for Ollama:** With 4 GB GPU VRAM and limited free system RAM when desktop apps are open, larger 7B+ local models are impractical; `qwen2.5:3b` (~1.9 GB) is used. On systems with NVIDIA driver `546.33` / CUDA `12.3`, Ollama `0.40.22` encounters a CUDA kernel error, so `call_ollama()` automatically falls back to CPU inference (`num_gpu=0`) on Ryzen 7 5800H (~11.7s for RAG Q&A). Updating the NVIDIA GPU driver or setting `OLLAMA_NUM_GPU=0` avoids the initial GPU attempt.
- **Stateless Q&A turns:** Each `/ask` request retrieves context from the latest question independently without multi-turn conversation memory.
- **Chunking granularity:** Character-based chunking (`800` chars / `150` overlap) may split dense multi-column PDF tables across chunks.

## Future Improvements

- Add OCR support for scanned solar site inspection PDFs.
- Add streaming token output in FastAPI and Streamlit for long local Ollama generations.
- Add structured PDF table extraction for electrical specification tables.
