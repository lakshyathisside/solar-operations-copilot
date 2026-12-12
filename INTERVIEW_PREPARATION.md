# Interview Preparation Guide: AI-Powered Solar Operations Copilot

This guide explains every core concept in the context of **this exact codebase**, so you can walk an interviewer through the architecture, design trade-offs, and implementation details with confidence.

---

## 1. What is RAG?

**Retrieval-Augmented Generation (RAG)** is an architecture that combines information retrieval with a Large Language Model (LLM). Instead of asking an LLM to rely solely on its pre-trained weights, the system first retrieves relevant passages from an external knowledge base and supplies them as context in the prompt.

**In this project:**
- **Retrieval:** `app/embeddings.py` + `app/vector_store.py` (Sentence Transformers + ChromaDB)
- **Augmentation & Generation:** `app/rag_pipeline.py` (`format_context_blocks()` + Anthropic Claude `messages.create()`)

---

## 2. Why is RAG needed?

Solar installation companies deal with equipment manuals, electrical ratings, roof clearances, and warranty clauses that are:
1. **Private or model-specific:** Pre-trained LLMs do not reliably know the exact $V_{oc}$, torque spec, or fault code `E04` of a specific vendor manual.
2. **Constantly updated:** New inverter firmware notes or updated 2026 warranty PDFs can be uploaded via `POST /upload` in seconds—no model fine-tuning required.
3. **High-stakes:** Inventing a wrong voltage limit or clearance can cause safety or warranty issues, so answers must be traceable to `[filename, Page X]`.

---

## 3. What are embeddings?

An **embedding** is a fixed-length list of floating-point numbers (a vector) that represents the semantic meaning of a piece of text. Texts with similar meanings end up close together in vector space, even if they use different exact words (for example, *"how long is the battery covered?"* and *"10 years OR 45 MWh total energy throughput"*).

**In this project:** `all-MiniLM-L6-v2` converts every chunk and every question into a **384-dimensional** float vector.

---

## 4. How does Sentence Transformers work?

`sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")` is a bi-encoder transformer model fine-tuned on large sentence-pair datasets to produce meaningful sentence/paragraph embeddings:
1. Input text is tokenized into subword tokens.
2. A MiniLM transformer encodes each token in context.
3. Mean pooling combines token vectors into one 384-dimensional vector.
4. In `app/embeddings.py`, `normalize_embeddings=True` scales every vector to unit length ($\|v\| = 1$).

We wrap it in a singleton `EmbeddingService` (`get_embedding_service()`) warmed up during FastAPI `lifespan` startup so weights load once into memory rather than on every HTTP request. Critically, **both `embed_texts()` (during `/upload`) and `embed_query()` (during `/ask`) call the exact same model** so vectors live in the same space.

---

## 5. What is semantic search?

Traditional keyword search looks for exact word matches. **Semantic search** compares the meaning of the user's question vector against every stored chunk vector in ChromaDB and returns the closest `top_k` matches—even when wording differs (e.g., querying *"open-circuit voltage"* matches *"Voc: 49.5 V"*).

---

## 6. What is cosine similarity?

Cosine similarity measures the cosine of the angle $\theta$ between two vectors $A$ and $B$:

$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$

It ranges from `-1` (opposite) to `1` (identical direction). When vectors are L2-normalized (`normalize_embeddings=True`), $\|A\| = \|B\| = 1$, so cosine similarity simplifies to the dot product $A \cdot B$.

**In `app/vector_store.py`:**
- We create the ChromaDB collection with `metadata={"hnsw:space": "cosine"}`.
- ChromaDB returns a cosine **distance** ($1 - \text{similarity}$), so we convert it back to a readable score via `similarity = max(0.0, min(1.0, 1.0 - float(distance)))`.

---

## 7. Why use ChromaDB?

ChromaDB fits this portfolio/MVP architecture well because:
1. **Embedded persistence:** `chromadb.PersistentClient(path=str(settings.chroma_db_dir))` persists vectors, raw chunk text, and metadata directly to `data/chroma_db/` with zero external database server setup.
2. **Metadata filtering:** Storing `document_id`, `filename`, `page_number`, and `total_pages` alongside each vector lets us implement `GET /documents` (listing uploaded files), duplicate checks (`where={"document_id": document_id}`), and `DELETE /documents/{document_id}` cleanly without a separate SQL database.
3. **Fast approximate nearest neighbor search:** Uses HNSW indexing out of the box.

---

## 8. What is chunking and chunk overlap?

**Chunking** (`app/text_chunker.py`) splits long PDF pages into smaller pieces (`CHUNK_SIZE=800` characters).
- **Why chunk:** Embedding an entire 20-page manual into one vector blurs specific details; smaller chunks keep each vector focused on one topic and keep LLM prompts concise.
- **Why overlap (`CHUNK_OVERLAP=150`):** If a specification spans the boundary between two chunks, repeating the trailing 150 characters at the start of the next chunk preserves full context.
- **Implementation detail:** `chunk_document()` chunks *per page* and uses `_find_split_point()` to prefer paragraph (`\n\n`), newline (`\n`), sentence (`. `), or space boundaries rather than slicing words in half, while keeping exact `page_number` metadata on every chunk.

---

## 9. How does the LLM API integration work in this application?

In `app/rag_pipeline.py`, `RAGPipeline.answer_question()` supports three interchangeable providers via `LLM_PROVIDER` (`gemini`, `groq`, or `claude`):
- **Gemini (`_call_gemini`)**: Sends a REST `POST` request to `generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` using `GEMINI_API_KEY` (free tier via Google AI Studio), passing `system_instruction` and `generationConfig: {"temperature": 0.0, "maxOutputTokens": 1024}`.
- **Groq (`_call_groq`)**: Sends an OpenAI-compatible REST `POST` request to `api.groq.com/openai/v1/chat/completions` using `GROQ_API_KEY` (free tier via Groq Console).
- **Claude (`_call_claude`)**: Uses `anthropic.Anthropic(api_key=...).messages.create(...)` with `system=SYSTEM_PROMPT` and `temperature=0.0`.

Separating retrieval from the LLM call through a single `LLM_PROVIDER` switch lets the app run free in development/demos while remaining trivial to switch to Claude or another enterprise model in production. We also map provider errors uniformly (`401` invalid key, `429` rate limit, `502` upstream/connection failure, `503` missing key).

---

## 10. How does the complete request-response cycle work?

Tracing `POST /ask` end-to-end:
1. User enters a question in Streamlit (`frontend/ui.py`), which sends `POST http://127.0.0.1:8000/ask` with `{"question": "...", "top_k": 4}`.
2. FastAPI validates the JSON body with `AskRequest` (`app/schemas.py`), rejecting blank questions (`422`).
3. `ask_question()` in `app/main.py` calls `RAGPipeline.answer_question()`.
4. If `vector_store.total_chunks() == 0`, it returns immediately without calling Claude.
5. Otherwise, `embedding_service.embed_query()` embeds the question using `all-MiniLM-L6-v2`.
6. `vector_store.similarity_search()` queries ChromaDB for the top-`k` `RetrievedChunk` objects.
7. `format_context_blocks()` builds the prompt context with filenames, page numbers, and similarity scores.
8. Claude generates a grounded answer; `main.py` wraps it into `AskResponse` (`answer`, `model_used`, `sources`).
9. Streamlit renders the answer and builds an expandable `Source References` panel displaying each chunk's filename, page, similarity score, and excerpt.

---

## 11. How are hallucinations reduced?

This codebase applies **five layers** of hallucination control:
1. **Retrieval gating:** Only top-$k$ relevant chunks are shown to the model rather than the whole knowledge base or ungrounded speculation.
2. **Empty-store short-circuit:** If zero chunks exist in ChromaDB, Claude is not called at all.
3. **Explicit `SYSTEM_PROMPT` constraints:** Instructs Claude to use *only* supplied excerpts and never invent specs or warranties.
4. **Low temperature (`temperature=0.0`):** Minimizes random token sampling.
5. **Mandatory citations + UI verification:** Prompt asks for `[filename, Page X]` inline, and `AskResponse.sources` exposes the exact raw excerpts in the Streamlit expander so the user can verify every claim.

---

## 12. What happens when the answer is not in the documents?

1. Semantic search still returns the closest top-$k$ chunks (even if their similarity score is low, e.g. `~0.30`).
2. Those chunks do not contain the requested fact.
3. Because `SYSTEM_PROMPT` explicitly instructs Claude: *"If the supplied excerpts do not contain enough information to answer the question, state clearly: 'I could not find that information in the uploaded solar documents.'"*, Claude refuses to answer from general knowledge.

*(Follow-up interview point: In production, we could also add a minimum similarity threshold—e.g. `min_similarity=0.35`—to skip calling Claude altogether when nothing clears the threshold.)*

---

## 13. Why use FastAPI?

1. **Automatic validation & serialization** via Pydantic (`AskRequest`, `AskResponse`, etc.).
2. **Built-in OpenAPI / Swagger UI** at `/docs` for instant interactive testing and Postman export.
3. **Clean `lifespan` support** (`@asynccontextmanager`) to preload the `SentenceTransformer` model and ChromaDB client once at startup.
4. **Clear separation of concerns:** Decoupling the REST API from `frontend/ui.py` means mobile apps, CLI tools, or Slack bots could reuse the exact same backend.

---

## 14. What is Pydantic?

**Pydantic** is a Python data validation library based on type annotations. In `app/schemas.py`:
- `AskRequest` enforces `min_length=1`, `max_length=2000`, `1 <= top_k <= 20`, and a custom `@field_validator("question")` that rejects whitespace-only strings.
- Response models (`UploadResponse`, `AskResponse`, `DocumentListResponse`, `DeleteDocumentResponse`, `HealthResponse`) guarantee consistent JSON structure and drive the Swagger documentation automatically.

---

## 15. What are the limitations of this implementation?

Be honest and concrete in interviews:
1. **No OCR:** Scanned image-only PDFs fail gracefully with HTTP `400` in `app/pdf_processor.py` because `pypdf` only reads embedded text.
2. **Fixed character chunking:** `CHUNK_SIZE=800` does not respect complex multi-column PDF tables or section headers cleanly.
3. **Dense-only retrieval:** Pure vector search can underperform on exact part numbers or error codes (e.g., `E04`) compared to hybrid BM25 + dense search.
4. **No similarity cutoff or reranker:** Top-$k$ chunks are always forwarded to Claude, even if all scores are weak.
5. **Single-user local persistence:** Local `PersistentClient` and `data/uploads/` assume single-instance deployment with no authentication or tenant isolation.
6. **Stateless turns:** Follow-up questions like *"What is its warranty?"* without naming the product rely only on the latest question string rather than rewriting the query using conversation history.

---

## 16. What would you change to make it production-ready?

1. **Ingestion upgrades:** Add OCR fallback (Tesseract / Document AI), table-aware PDF parsing, and background job queues (Celery/RQ) for large PDFs so `/upload` doesn't block HTTP workers.
2. **Retrieval upgrades:** Add hybrid search (BM25 + dense vectors), a cross-encoder reranker, a similarity confidence threshold, and query rewriting for multi-turn chat.
3. **Evaluation & observability:** Build a golden Q&A evaluation suite (measuring Recall@k and faithfulness/groundedness) plus structured logging, latency tracking, and token-cost metrics.
4. **Infrastructure & security:** Move metadata to PostgreSQL, store PDFs in S3/GCS, run a managed vector database (Qdrant, pgvector, or Chroma server), add JWT/OAuth2 auth with per-company namespaces, and containerize with Docker + CI/CD.
5. **Streaming UX:** Stream Claude tokens over SSE to Streamlit so users see answers appear progressively.
