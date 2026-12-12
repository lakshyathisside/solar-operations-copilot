"""End-to-end verification script for the Solar Operations Copilot backend.

Tests Scenarios 1-9 across live restarted uvicorn processes and verifies
provider orchestration for Gemini (free tier), Groq (free tier), and Claude.
"""

from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
from fastapi.testclient import TestClient
import httpx
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.embeddings import get_embedding_service
from app.main import app
from app.rag_pipeline import RAGPipeline
from app.vector_store import get_vector_store


def start_uvicorn(port: int) -> tuple[subprocess.Popen, str]:
    python_exe = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
    proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(45):
        try:
            resp = requests.get(f"{base_url}/health", timeout=2)
            if resp.status_code == 200:
                return proc, base_url
        except requests.RequestException:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"Uvicorn failed to become healthy on port {port}.")


def _mock_http_response(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = str(payload)
    return resp


def main() -> None:
    sample_dir = PROJECT_ROOT / "sample_docs"
    sample_pdfs = sorted(sample_dir.glob("*.pdf"))
    assert len(sample_pdfs) == 3, f"Expected 3 sample PDFs in {sample_dir}, found {len(sample_pdfs)}"

    uploaded_ids: list[str] = []

    # --- Phase 1: Live server #1 (Health, invalid upload, multi-PDF, duplicate skip) ---
    proc1, base1 = start_uvicorn(8011)
    try:
        health = requests.get(f"{base1}/health", timeout=5).json()
        assert "llm_provider" in health and "llm_model" in health
        print(f"[PASS] GET /health: provider={health['llm_provider']}, model={health['llm_model']}")

        # Scenario 2: Invalid file extension + spoofed PDF header
        r_txt = requests.post(f"{base1}/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert r_txt.status_code == 400, r_txt.text
        r_spoof = requests.post(
            f"{base1}/upload",
            files={"file": ("spoof.pdf", b"not real pdf bytes", "application/pdf")},
        )
        assert r_spoof.status_code == 400, r_spoof.text
        print("[PASS] Scenario 2: Invalid file & spoofed PDF rejected with HTTP 400.")

        # Scenarios 1 & 6: Upload all 3 sample solar PDFs
        for pdf_path in sample_pdfs:
            with pdf_path.open("rb") as fh:
                r_up = requests.post(
                    f"{base1}/upload",
                    files={"file": (pdf_path.name, fh, "application/pdf")},
                )
            assert r_up.status_code == 201, r_up.text
            data = r_up.json()
            uploaded_ids.append(data["document_id"])
            print(
                f"[PASS] Uploaded {data['filename']}: "
                f"pages={data['total_pages']}, chunks={data['chunks_created']}, id={data['document_id']}"
            )

        # Duplicate upload prevention
        with sample_pdfs[0].open("rb") as fh:
            r_dup = requests.post(
                f"{base1}/upload",
                files={"file": (sample_pdfs[0].name, fh, "application/pdf")},
            )
        assert r_dup.status_code == 200 and r_dup.json()["already_indexed"] is True
        print("[PASS] Duplicate upload skipped without re-indexing.")
    finally:
        proc1.terminate()
        proc1.wait(timeout=10)

    # --- Phase 2: Live server #2 (Restart persistence, missing key, delete) ---
    proc2, base2 = start_uvicorn(8012)
    try:
        r_docs = requests.get(f"{base2}/documents", timeout=10)
        assert r_docs.status_code == 200
        docs_payload = r_docs.json()
        assert docs_payload["total_documents"] == 3
        assert docs_payload["total_chunks"] >= 8
        print(
            f"[PASS] Scenario 7: After restart, {docs_payload['total_documents']} docs "
            f"and {docs_payload['total_chunks']} chunks persisted in ChromaDB."
        )

        # Scenario 9a: Missing API key returns 503 gracefully
        if not settings.is_api_key_configured:
            r_ask = requests.post(
                f"{base2}/ask",
                json={"question": "What is the Voc of the SunPeak 450W panel?"},
                timeout=10,
            )
            assert r_ask.status_code == 503, r_ask.text
            print(f"[PASS] Scenario 9a: Missing API key handled cleanly (503: {r_ask.json()['detail']})")

        # Scenario 8: Delete one document, verify count drops from 3 -> 2
        target_id = uploaded_ids[0]
        r_del = requests.delete(f"{base2}/documents/{target_id}", timeout=10)
        assert r_del.status_code == 200, r_del.text
        r_after = requests.get(f"{base2}/documents", timeout=10).json()
        assert r_after["total_documents"] == 2
        print(f"[PASS] Scenario 8: Deleted {target_id}; remaining documents = {r_after['total_documents']}")
    finally:
        proc2.terminate()
        proc2.wait(timeout=10)

    # --- Phase 3: Retrieval accuracy + Gemini / Groq / Claude provider tests ---
    with TestClient(app) as client:
        with sample_pdfs[0].open("rb") as fh:
            client.post("/upload", files={"file": (sample_pdfs[0].name, fh, "application/pdf")})

        emb = get_embedding_service()
        vs = get_vector_store()

        # Scenario 3: Answer exists in a specific document & page
        hits_voc = vs.similarity_search(
            emb.embed_query("What is the open-circuit voltage Voc of SunPeak 450W?"), top_k=3
        )
        assert hits_voc[0].filename == "SunPeak_450W_Solar_Panel_Manual.pdf"
        assert hits_voc[0].page_number == 1
        assert "49.5 V" in hits_voc[0].text
        print(
            f"[PASS] Scenario 3 (Retrieval): Top hit = {hits_voc[0].filename} "
            f"p.{hits_voc[0].page_number} (sim={hits_voc[0].similarity_score})"
        )

        # Scenario 4: Out-of-scope question
        hits_oos = vs.similarity_search(
            emb.embed_query("What is the Mars rover solar array wind tunnel speed?"), top_k=3
        )
        assert all("Mars rover" not in h.text for h in hits_oos)
        print(
            f"[PASS] Scenario 4 (Retrieval): Out-of-scope query has no matching content "
            f"(top sim={hits_oos[0].similarity_score})."
        )

        # Scenario 5: Multi-document / multi-chunk query
        hits_multi = vs.similarity_search(
            emb.embed_query(
                "Compare the inverter MPPT voltage range and the battery 10-year warranty throughput."
            ),
            top_k=4,
        )
        retrieved_files = {h.filename for h in hits_multi}
        assert len(retrieved_files) >= 2
        print(f"[PASS] Scenario 5 (Multi-chunk retrieval): Retrieved across {sorted(retrieved_files)}")

        # Gemini provider round-trip & invalid-key mapping (mocked HTTP)
        gemini_pipe = RAGPipeline(emb, vs, provider="gemini", api_key="fake-gemini-key", model_name="gemini-3.8-flash")
        ok_gemini = _mock_http_response(
            200, {"candidates": [{"content": {"parts": [{"text": "Voc is 49.5 V [SunPeak_450W_Solar_Panel_Manual.pdf, Page 1]."}]}}]}
        )
        with patch("app.rag_pipeline.requests.post", return_value=ok_gemini):
            with patch("app.main.get_rag_pipeline", return_value=gemini_pipe):
                r_gem = client.post("/ask", json={"question": "What is the Voc?", "top_k": 3})
        assert r_gem.status_code == 200 and r_gem.json()["model_used"] == "gemini:gemini-3.8-flash"
        print("[PASS] Gemini /ask orchestration check PASSED.")

        bad_gemini = _mock_http_response(400, {"error": {"message": "API key not valid. Please pass a valid API key."}})
        with patch("app.rag_pipeline.requests.post", return_value=bad_gemini):
            with patch("app.main.get_rag_pipeline", return_value=gemini_pipe):
                r_gem_bad = client.post("/ask", json={"question": "What is the Voc?"})
        assert r_gem_bad.status_code == 401
        print("[PASS] Gemini invalid API key maps to HTTP 401.")

        # Groq provider round-trip & invalid-key mapping (mocked HTTP)
        groq_pipe = RAGPipeline(emb, vs, provider="groq", api_key="fake-groq-key", model_name="openai/gpt-oss-20b")
        ok_groq = _mock_http_response(
            200, {"choices": [{"message": {"content": "Voc is 49.5 V [SunPeak_450W_Solar_Panel_Manual.pdf, Page 1]."}}]}
        )
        with patch("app.rag_pipeline.requests.post", return_value=ok_groq):
            with patch("app.main.get_rag_pipeline", return_value=groq_pipe):
                r_groq = client.post("/ask", json={"question": "What is the Voc?", "top_k": 3})
        assert r_groq.status_code == 200 and r_groq.json()["model_used"] == "groq:openai/gpt-oss-20b"
        print("[PASS] Groq /ask orchestration check PASSED.")

        bad_groq = _mock_http_response(401, {"error": {"message": "Invalid API Key"}})
        with patch("app.rag_pipeline.requests.post", return_value=bad_groq):
            with patch("app.main.get_rag_pipeline", return_value=groq_pipe):
                r_groq_bad = client.post("/ask", json={"question": "What is the Voc?"})
        assert r_groq_bad.status_code == 401
        print("[PASS] Groq invalid API key maps to HTTP 401.")

        # Claude provider round-trip & invalid-key mapping (mocked SDK)
        claude_pipe = RAGPipeline(emb, vs, provider="claude", api_key="fake-claude-key", model_name="claude-sonnet-4-20250514")
        fake_msg = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Voc is 49.5 V [SunPeak_450W_Solar_Panel_Manual.pdf, Page 1].")]
        )
        mock_claude_client = MagicMock()
        mock_claude_client.messages.create.return_value = fake_msg
        with patch.object(RAGPipeline, "_create_claude_client", return_value=mock_claude_client):
            with patch("app.main.get_rag_pipeline", return_value=claude_pipe):
                r_cl = client.post("/ask", json={"question": "What is the Voc?", "top_k": 3})
        assert r_cl.status_code == 200 and r_cl.json()["model_used"] == "claude:claude-sonnet-4-20250514"
        print("[PASS] Claude /ask orchestration check PASSED.")

        dummy_resp = httpx.Response(status_code=401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
        auth_err = anthropic.AuthenticationError("invalid x-api-key", response=dummy_resp, body=None)
        bad_claude = MagicMock()
        bad_claude.messages.create.side_effect = auth_err
        with patch.object(RAGPipeline, "_create_claude_client", return_value=bad_claude):
            with patch("app.main.get_rag_pipeline", return_value=claude_pipe):
                r_cl_bad = client.post("/ask", json={"question": "What is the Voc?"})
        assert r_cl_bad.status_code == 401
        print("[PASS] Claude invalid API key maps to HTTP 401.")

        # Final cleanup so data/uploads and data/chroma_db start clean
        for doc in client.get("/documents").json()["documents"]:
            client.delete(f"/documents/{doc['document_id']}")
        assert client.get("/documents").json()["total_documents"] == 0
        print("[PASS] Cleanup complete: 0 documents left in persistent store.")


if __name__ == "__main__":
    main()
