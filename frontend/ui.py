"""Streamlit frontend for the AI-Powered Solar Operations Copilot.

Communicates with the FastAPI backend over HTTP to upload/manage PDF
documents and run grounded RAG question answering with hybrid multi-LLM
routing (Auto fallback, Groq, Gemini, Ollama) and Local-Only Privacy Mode.
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_UPLOAD = 120
REQUEST_TIMEOUT_ASK = 90
REQUEST_TIMEOUT_DEFAULT = 15

PROVIDER_LABELS = {
    "Auto": "auto",
    "Groq": "groq",
    "Gemini": "gemini",
    "Ollama (Local)": "ollama",
}


def get_health_status() -> tuple[dict[str, Any] | None, str | None]:
    """Fetch backend health metadata from GET /health."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=REQUEST_TIMEOUT_DEFAULT)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"Backend returned HTTP {resp.status_code}."
    except requests.RequestException as exc:
        return None, f"Cannot reach backend at {BACKEND_URL}: {exc}"


def fetch_documents() -> tuple[list[dict[str, Any]], int, str | None]:
    """Fetch the list of indexed documents from GET /documents."""
    try:
        resp = requests.get(f"{BACKEND_URL}/documents", timeout=REQUEST_TIMEOUT_DEFAULT)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("documents", []), data.get("total_chunks", 0), None
        detail = resp.json().get("detail", resp.text)
        return [], 0, f"Failed to load documents: {detail}"
    except requests.RequestException as exc:
        return [], 0, f"Cannot connect to backend: {exc}"


def upload_pdf_to_backend(uploaded_file: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Send a single uploaded PDF to POST /upload."""
    try:
        files = {
            "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf"),
        }
        resp = requests.post(
            f"{BACKEND_URL}/upload",
            files=files,
            timeout=REQUEST_TIMEOUT_UPLOAD,
        )
        data = resp.json()
        if resp.status_code in (200, 201):
            return data, None
        return None, str(data.get("detail", f"Upload failed (HTTP {resp.status_code})."))
    except requests.RequestException as exc:
        return None, f"Upload request failed: {exc}"
    except ValueError:
        return None, "Received a non-JSON response from the backend."


def delete_document_from_backend(document_id: str) -> tuple[bool, str]:
    """Delete an indexed document and its chunks via DELETE /documents/{id}."""
    try:
        resp = requests.delete(
            f"{BACKEND_URL}/documents/{document_id}",
            timeout=REQUEST_TIMEOUT_DEFAULT,
        )
        data = resp.json()
        if resp.status_code == 200:
            return True, str(data.get("message", "Document deleted."))
        return False, str(data.get("detail", f"Delete failed (HTTP {resp.status_code})."))
    except requests.RequestException as exc:
        return False, f"Delete request failed: {exc}"


def ask_question_to_backend(
    question: str,
    top_k: int,
    provider: str,
    local_only: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Submit a natural-language question to POST /ask."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ask",
            json={
                "question": question,
                "top_k": top_k,
                "provider": provider,
                "local_only": local_only,
            },
            timeout=REQUEST_TIMEOUT_ASK,
        )
        data = resp.json()
        if resp.status_code == 200:
            return data, None
        return None, str(data.get("detail", f"Query failed (HTTP {resp.status_code})."))
    except requests.RequestException as exc:
        return None, f"Could not reach backend: {exc}"
    except ValueError:
        return None, "Received an invalid response from the backend."


def summarize_document_on_backend(
    document_ids: list[str],
    style: str,
    provider: str,
    local_only: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Request a grounded document summary from POST /summarize."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/summarize",
            json={
                "document_ids": document_ids,
                "style": style,
                "provider": provider,
                "local_only": local_only,
            },
            timeout=REQUEST_TIMEOUT_ASK,
        )
        data = resp.json()
        if resp.status_code == 200:
            return data, None
        return None, str(data.get("detail", f"Summarization failed (HTTP {resp.status_code})."))
    except requests.RequestException as exc:
        return None, f"Could not reach backend: {exc}"
    except ValueError:
        return None, "Received an invalid response from the backend."


def render_source_references(sources: list[dict[str, Any]]) -> None:
    """Display expandable source citations under an assistant answer."""
    if not sources:
        return

    with st.expander(f"Source References ({len(sources)} retrieved chunk(s))", expanded=False):
        for idx, src in enumerate(sources, start=1):
            filename = src.get("filename", "unknown.pdf")
            page_num = src.get("page_number", "?")
            score = src.get("similarity_score", 0.0)
            excerpt = src.get("excerpt", "")

            st.markdown(
                f"**{idx}. {filename}** — Page `{page_num}` "
                f"(Similarity: `{score:.4f}`)"
            )
            st.caption(excerpt)
            if idx < len(sources):
                st.divider()


def render_answer_metadata(msg: dict[str, Any]) -> None:
    """Display provider/model attribution, response latency, and fallback status."""
    provider_used = str(msg.get("provider_used", "")).upper()
    model_used = str(msg.get("model_used", ""))
    is_local = bool(msg.get("local_only", False))
    fallback_triggered = bool(msg.get("fallback_triggered", False))
    fallback_reason = msg.get("fallback_reason")
    total_s = msg.get("total_time_seconds")
    retrieval_s = msg.get("retrieval_time_seconds")
    generation_s = msg.get("generation_time_seconds")

    parts: list[str] = []
    if provider_used:
        mode_tag = " • Local-Only Privacy Mode" if is_local else ""
        parts.append(f"Provider: **{provider_used}** (`{model_used}`){mode_tag}")
    if total_s is not None:
        timing_detail = f"Total: `{float(total_s):.2f}s`"
        if retrieval_s is not None and generation_s is not None:
            timing_detail += f" (Retrieval: `{float(retrieval_s):.2f}s`, LLM: `{float(generation_s):.2f}s`)"
        parts.append(timing_detail)
    parts.append(f"Fallback: `{'Yes' if fallback_triggered else 'No'}`")

    if parts:
        st.caption(" | ".join(parts))

    if fallback_triggered:
        st.warning(f"Automatic LLM fallback occurred: {fallback_reason or 'Switched to backup provider.'}")


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def main() -> None:
    st.set_page_config(
        page_title="Solar Operations Copilot",
        page_icon="☀️",
        layout="wide",
    )
    init_session_state()

    # --- Sidebar: LLM Controls, Upload, Document List, Retrieval Settings ---
    with st.sidebar:
        st.header("LLM & Privacy Controls")

        health, health_err = get_health_status()
        default_local_only = False
        if health_err:
            st.error(health_err)
        else:
            st.success("Backend Connected")
            default_local_only = bool(health.get("local_only_mode", False))

        local_only = st.toggle(
            "Local-Only Privacy Mode",
            value=default_local_only,
            help="When enabled, document text and questions never leave your computer (uses local Ollama only).",
        )

        if local_only:
            st.info("Privacy Mode ON: Questions and document excerpts stay on this computer (Ollama only; cloud providers disabled).")
            selected_provider = "ollama"
            st.selectbox(
                "LLM Provider",
                options=["Ollama (Local)"],
                disabled=True,
                help="Disable Local-Only Privacy Mode to select cloud providers.",
            )
        else:
            st.caption(
                "Cloud providers (Groq / Gemini) send your question and retrieved document excerpts to external APIs. "
                "Enable Local-Only Privacy Mode to keep all data offline."
            )
            label_choices = list(PROVIDER_LABELS.keys())
            selected_label = st.selectbox(
                "LLM Provider",
                options=label_choices,
                index=0,
                help="Auto runs Groq -> Gemini -> Ollama on provider failure. Manual options use only the selected provider.",
            )
            selected_provider = PROVIDER_LABELS[selected_label]

        if health and not health_err:
            providers_info = health.get("providers", {})
            with st.expander("Provider Readiness", expanded=False):
                for pname in ("groq", "gemini", "ollama"):
                    info = providers_info.get(pname, {})
                    model_name = info.get("model", "")
                    if pname == "ollama":
                        reachable = info.get("reachable", False)
                        ready = info.get("configured", False)
                        badge = "Ready" if (reachable and ready) else ("Running (pull model)" if reachable else "Offline")
                        st.markdown(f"- **OLLAMA** (`{model_name}`): {badge}")
                    else:
                        badge = "Configured" if info.get("configured") else "No API key"
                        st.markdown(f"- **{pname.upper()}** (`{model_name}`): {badge}")

        st.divider()
        st.header("Document Knowledge Base")
        st.subheader("Upload Solar PDFs")
        uploaded_files = st.file_uploader(
            "Select manuals, datasheets, or warranties",
            type=["pdf"],
            accept_multiple_files=True,
            help="Supported: text-based PDFs up to the configured max file size.",
        )

        if st.button("Upload & Index PDFs", use_container_width=True, type="primary"):
            if not uploaded_files:
                st.warning("Please choose at least one PDF file first.")
            else:
                for pdf_file in uploaded_files:
                    with st.spinner(f"Processing {pdf_file.name}..."):
                        result, err = upload_pdf_to_backend(pdf_file)
                    if err:
                        st.error(f"{pdf_file.name}: {err}")
                    elif result:
                        if result.get("already_indexed"):
                            st.info(f"{pdf_file.name}: {result.get('message')}")
                        else:
                            st.success(f"{pdf_file.name}: {result.get('message')}")
                st.rerun()

        st.divider()
        st.subheader("Retrieval Settings")
        top_k = st.slider(
            "Top-K chunks to retrieve",
            min_value=1,
            max_value=10,
            value=4,
            help="Controls how many relevant document chunks are sent to the LLM.",
        )

        st.divider()
        st.subheader("Uploaded Documents")
        docs, total_chunks, docs_err = fetch_documents()
        if docs_err:
            st.error(docs_err)
        elif not docs:
            st.info("No documents uploaded yet.")
        else:
            st.caption(f"{len(docs)} document(s) | {total_chunks} total chunk(s)")
            for doc in docs:
                doc_id = doc["document_id"]
                col_info, col_del = st.columns([4, 1])
                with col_info:
                    st.markdown(f"**{doc['filename']}**")
                    st.caption(
                        f"Pages: {doc['total_pages']} | Chunks: {doc['chunk_count']} | ID: `{doc_id}`"
                    )
                with col_del:
                    if st.button("🗑️", key=f"del_{doc_id}", help=f"Delete {doc['filename']}"):
                        with st.spinner("Deleting document..."):
                            ok, msg = delete_document_from_backend(doc_id)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

    # --- Main Area: Title, New Conversation, Chat History ---
    header_col, action_col = st.columns([5, 1.5])
    with header_col:
        st.title("Solar Operations Copilot")
        st.caption(
            "Hybrid Multi-LLM RAG Assistant • Ask technical questions about your uploaded "
            "solar panels, inverters, batteries, installation guidelines, and warranties."
        )
    with action_col:
        st.write("")
        if st.button("New Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Render optional Document Summarization panel when documents exist
    if docs:
        with st.expander("Document Summarization", expanded=False):
            doc_options = {f"{d['filename']} ({d['total_pages']}p)": d["document_id"] for d in docs}
            selected_doc_label = st.selectbox(
                "Select PDF to summarize",
                options=list(doc_options.keys()),
                key="summary_doc_select",
            )
            style_map = {
                "Short summary": "short",
                "Detailed summary": "detailed",
                "Key takeaways": "takeaways",
            }
            selected_style_label = st.selectbox(
                "Summary type",
                options=list(style_map.keys()),
                key="summary_style_select",
            )
            if st.button("Generate Summary", key="generate_summary_btn"):
                with st.spinner("Generating grounded summary..."):
                    sum_data, sum_err = summarize_document_on_backend(
                        document_ids=[doc_options[selected_doc_label]],
                        style=style_map[selected_style_label],
                        provider=selected_provider,
                        local_only=local_only,
                    )
                if sum_err:
                    st.error(sum_err)
                elif sum_data:
                    st.markdown(sum_data.get("summary", ""))
                    sum_lat = round(float(sum_data.get("latency_ms", 0)) / 1000.0, 2)
                    st.caption(
                        f"Provider: **{str(sum_data.get('provider_used', '')).upper()}** "
                        f"(`{sum_data.get('model_used', '')}`) | Total: `{sum_lat:.2f}s` | "
                        f"Fallback: `{'Yes' if sum_data.get('fallback_triggered') else 'No'}`"
                    )
                    if sum_data.get("fallback_triggered"):
                        st.warning(f"Fallback occurred: {sum_data.get('fallback_reason')}")

    # Render previous chat messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_answer_metadata(msg)
                if msg.get("sources"):
                    render_source_references(msg["sources"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your solar documentation..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            spinner_label = (
                "Searching local documents and running local Ollama..."
                if local_only or selected_provider == "ollama"
                else "Searching documents and generating grounded answer..."
            )
            with st.spinner(spinner_label):
                response_data, err = ask_question_to_backend(
                    question=prompt,
                    top_k=top_k,
                    provider=selected_provider,
                    local_only=local_only,
                )

            if err:
                error_text = f"Error: {err}"
                st.error(error_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_text, "sources": []}
                )
            elif response_data:
                answer = response_data.get("answer", "")
                sources = response_data.get("sources", [])
                assistant_record = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "provider_used": response_data.get("provider_used", ""),
                    "model_used": response_data.get("model_used", ""),
                    "fallback_triggered": response_data.get("fallback_triggered", False),
                    "fallback_reason": response_data.get("fallback_reason"),
                    "local_only": response_data.get("local_only", local_only),
                    "retrieval_time_seconds": response_data.get("retrieval_time_seconds", 0.0),
                    "generation_time_seconds": response_data.get("generation_time_seconds", 0.0),
                    "total_time_seconds": response_data.get("total_time_seconds", 0.0),
                }
                st.markdown(answer)
                render_answer_metadata(assistant_record)
                render_source_references(sources)
                st.session_state.messages.append(assistant_record)


if __name__ == "__main__":
    main()
