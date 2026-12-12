"""Comprehensive end-to-end verification suite for Solar Operations Copilot.

Preserves existing indexed solar documents in `data/uploads/` and `data/chroma_db/`.
Minimizes live cloud API calls while thoroughly verifying live Groq, live Ollama,
mocked multi-provider fallback, local-only privacy mode, latency tracking,
persistence across restarts, and document summarization.
"""

from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.main import app


def make_temp_pdf(line_text: str) -> bytes:
    esc = line_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 50 750 Td ({esc}) Tj ET".encode("latin1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [4 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1")
        + stream
        + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    out.extend(f"trailer\n<< /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin1"))
    return bytes(out)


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
    # --- 15 & 16: Restart persistence & backend/frontend startup ---
    proc1, base1 = start_uvicorn(8011)
    try:
        h1 = requests.get(f"{base1}/health", timeout=5).json()
        docs1 = requests.get(f"{base1}/documents", timeout=5).json()
        assert h1["status"] == "ok" and docs1["total_documents"] >= 3
        print(f"[PASS] Backend startup & /health OK (docs={docs1['total_documents']}, chunks={docs1['total_chunks']})")
    finally:
        proc1.terminate()
        proc1.wait(timeout=10)

    proc2, base2 = start_uvicorn(8012)
    try:
        docs2 = requests.get(f"{base2}/documents", timeout=5).json()
        assert docs2["total_documents"] == docs1["total_documents"]
        assert docs2["total_chunks"] == docs1["total_chunks"]
        print(f"[PASS] Restart persistence verified (docs={docs2['total_documents']}, chunks={docs2['total_chunks']})")
    finally:
        proc2.terminate()
        proc2.wait(timeout=10)

    # Check Streamlit frontend startup
    st_proc = subprocess.Popen(
        [
            str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m",
            "streamlit",
            "run",
            "frontend/ui.py",
            "--server.headless",
            "true",
            "--server.port",
            "8512",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        st_ok = False
        for _ in range(25):
            try:
                r_st = requests.get("http://127.0.0.1:8512/_stcore/health", timeout=2)
                if r_st.status_code == 200:
                    st_ok = True
                    break
            except requests.RequestException:
                time.sleep(1)
        assert st_ok, "Streamlit did not become healthy"
        print("[PASS] Frontend Streamlit startup verified (/ _stcore/health == 200)")
    finally:
        st_proc.terminate()
        st_proc.wait(timeout=10)

    # --- TestClient suite (preserves existing 3 solar PDFs) ---
    with TestClient(app) as client:
        # 1 & 14: Upload temp valid PDF + invalid input checks + clean up only temp PDF
        r_bad_ext = client.post("/upload", files={"file": ("bad.txt", b"hello", "text/plain")})
        assert r_bad_ext.status_code == 400
        r_spoof = client.post("/upload", files={"file": ("spoof.pdf", b"not pdf", "application/pdf")})
        assert r_spoof.status_code == 400
        r_blank_q = client.post("/ask", json={"question": "   "})
        assert r_blank_q.status_code == 422
        print("[PASS] Scenario 14: Invalid file, spoofed PDF (400), and blank question (422) rejected.")

        temp_pdf = make_temp_pdf("Solar Roof Anchor Bolt Torque Specification: 22 N-m.")
        r_up = client.post("/upload", files={"file": ("temp_anchor_spec.pdf", temp_pdf, "application/pdf")})
        assert r_up.status_code == 201
        temp_id = r_up.json()["document_id"]
        r_del = client.delete(f"/documents/{temp_id}")
        assert r_del.status_code == 200
        print("[PASS] Scenario 1: Valid PDF uploaded (201) and cleaned up without disturbing existing docs.")

        # 6: Live Groq call (single minimal question)
        if settings.is_provider_configured("groq"):
            r_groq = client.post(
                "/ask",
                json={
                    "question": "What is the open-circuit voltage Voc of the SunPeak 450W solar panel?",
                    "top_k": 3,
                    "provider": "groq",
                    "local_only": False,
                },
            )
            assert r_groq.status_code == 200, r_groq.text
            g_data = r_groq.json()
            assert g_data["provider_used"] == "groq"
            assert "49.5" in g_data["answer"]
            assert g_data["fallback_triggered"] is False
            assert g_data["total_time_seconds"] > 0
            assert any(s["filename"] == "SunPeak_450W_Solar_Panel_Manual.pdf" and s["page_number"] == 1 for s in g_data["sources"])
            print(
                f"[PASS] Scenario 2, 5, 6, 13 (Live Groq): model={g_data['model_used']}, "
                f"total={g_data['total_time_seconds']}s, ret={g_data['retrieval_time_seconds']}s, gen={g_data['generation_time_seconds']}s"
            )
        else:
            print("[SKIP] Scenario 6 (Live Groq): GROQ_API_KEY not configured.")

        # 7: Live Gemini check (single minimal call)
        if settings.is_provider_configured("gemini"):
            r_gem = client.post(
                "/ask",
                json={
                    "question": "What is the MPPT operating voltage range of the VoltGrid 10kW inverter?",
                    "top_k": 3,
                    "provider": "gemini",
                    "local_only": False,
                },
            )
            if r_gem.status_code == 200:
                gem_data = r_gem.json()
                print(
                    f"[PASS] Scenario 7 (Live Gemini): model={gem_data['model_used']}, "
                    f"total={gem_data['total_time_seconds']}s"
                )
            else:
                print(f"[INFO] Scenario 7 (Live Gemini): HTTP {r_gem.status_code} -> {r_gem.json().get('detail')}")
        else:
            print("[SKIP] Scenario 7 (Live Gemini): GEMINI_API_KEY not configured.")

        # 8, 3, 4, 5, 12, 13, 17: Live Ollama tests (only if model is pulled)
        health = client.get("/health").json()
        ollama_info = health["providers"]["ollama"]
        if ollama_info["reachable"] and ollama_info["configured"]:
            # Scenario 8 & 12: Live Ollama in local_only mode
            r_ol = client.post(
                "/ask",
                json={
                    "question": "What is the linear power output warranty period of the SunPeak 450W panel?",
                    "top_k": 3,
                    "provider": "ollama",
                    "local_only": True,
                },
            )
            assert r_ol.status_code == 200, r_ol.text
            ol_data = r_ol.json()
            assert ol_data["provider_used"] == "ollama" and ol_data["local_only"] is True
            assert "25" in ol_data["answer"]
            assert ol_data["total_time_seconds"] > 0
            print(
                f"[PASS] Scenario 8 & 13 (Live Ollama): model={ol_data['model_used']}, "
                f"total={ol_data['total_time_seconds']}s (ret={ol_data['retrieval_time_seconds']}s, gen={ol_data['generation_time_seconds']}s)"
            )

            # Scenario 3: Unanswerable question (legitimate refusal, NOT fallback)
            r_oos = client.post(
                "/ask",
                json={
                    "question": "What is the top speed of a Mars rover in kilometers per hour?",
                    "top_k": 3,
                    "provider": "auto",
                    "local_only": True,
                },
            )
            assert r_oos.status_code == 200, r_oos.text
            oos_data = r_oos.json()
            assert oos_data["fallback_triggered"] is False
            assert "could not find" in oos_data["answer"].lower()
            print("[PASS] Scenario 3 (Live Ollama unanswerable): Refused cleanly with no fallback.")

            # Scenario 4: Cross-document question
            r_multi = client.post(
                "/ask",
                json={
                    "question": "Compare the VoltGrid inverter standard warranty and the LFP battery warranty years.",
                    "top_k": 4,
                    "provider": "ollama",
                    "local_only": True,
                },
            )
            assert r_multi.status_code == 200, r_multi.text
            src_files = {s["filename"] for s in r_multi.json()["sources"]}
            assert len(src_files) >= 2
            print(f"[PASS] Scenario 4 (Multi-doc): Sources spanned {sorted(src_files)}")

            # Scenario 17: Summarization via Ollama + local_only
            docs_list = client.get("/documents").json()["documents"]
            battery_doc = [d for d in docs_list if "Battery" in d["filename"]][0]
            r_sum = client.post(
                "/summarize",
                json={
                    "document_ids": [battery_doc["document_id"]],
                    "style": "short",
                    "provider": "ollama",
                    "local_only": True,
                },
            )
            assert r_sum.status_code == 200, r_sum.text
            sum_data = r_sum.json()
            assert sum_data["provider_used"] == "ollama" and sum_data["local_only"] is True
            assert len(sum_data["summary"]) > 20
            print(f"[PASS] Scenario 17 (Summarization via Ollama): {len(sum_data['summary'])} chars, latency={sum_data['latency_ms']}ms")
        else:
            print("[SKIP] Live Ollama tests: model not ready yet.")

        # --- Mocked Failure, Fallback, Manual Selection, and Privacy Isolation ---
        real_post = requests.post

        # Scenario 9: Groq rate-limit (429) -> fallback to Gemini
        def mock_groq_429_gemini_ok(url, **kwargs):
            if "api.groq.com" in url:
                return _mock_http_response(429, {"error": {"message": "Rate limit exceeded"}})
            if "generativelanguage.googleapis.com" in url:
                return _mock_http_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "Voc is 49.5 V [SunPeak_450W_Solar_Panel_Manual.pdf, Page 1]."}]}}]},
                )
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("app.llm_providers.requests.post", side_effect=mock_groq_429_gemini_ok):
            r_fb1 = client.post("/ask", json={"question": "What is Voc?", "provider": "auto", "local_only": False})
        assert r_fb1.status_code == 200
        d_fb1 = r_fb1.json()
        assert d_fb1["provider_used"] == "gemini" and d_fb1["fallback_triggered"] is True
        print(f"[PASS] Scenario 9 (Mocked Groq 429 -> Gemini): {d_fb1['fallback_reason']}")

        # Scenario 10a: Groq 502 + Gemini timeout -> fallback to Ollama
        def mock_cloud_fail_ollama_ok(url, **kwargs):
            if "api.groq.com" in url:
                return _mock_http_response(503, {"error": {"message": "Service unavailable"}})
            if "generativelanguage.googleapis.com" in url:
                raise requests.Timeout("timed out")
            if "127.0.0.1:11434" in url:
                return _mock_http_response(200, {"message": {"content": "Voc is 49.5 V [SunPeak_450W_Solar_Panel_Manual.pdf, Page 1]."}})
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("app.llm_providers.requests.post", side_effect=mock_cloud_fail_ollama_ok):
            r_fb2 = client.post("/ask", json={"question": "What is Voc?", "provider": "auto", "local_only": False})
        assert r_fb2.status_code == 200
        d_fb2 = r_fb2.json()
        assert d_fb2["provider_used"] == "ollama" and d_fb2["fallback_triggered"] is True
        print(f"[PASS] Scenario 10a (Mocked Groq+Gemini fail -> Ollama): {d_fb2['fallback_reason']}")

        # Scenario 10b: All 3 providers fail -> error returned, no API keys leaked
        fake_groq_tok = "gsk_" + "secret123456789"
        fake_gem_tok = "AIza" + "SecretKey123456"

        def mock_all_fail(url, **kwargs):
            if "api.groq.com" in url:
                return _mock_http_response(429, {"error": {"message": f"Groq limit {fake_groq_tok}"}})
            if "generativelanguage.googleapis.com" in url:
                return _mock_http_response(503, {"error": {"message": f"Gemini down {fake_gem_tok}"}})
            if "127.0.0.1:11434" in url:
                raise requests.ConnectionError("Connection refused")
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("app.llm_providers.requests.post", side_effect=mock_all_fail):
            r_all_fail = client.post("/ask", json={"question": "What is Voc?", "provider": "auto", "local_only": False})
        assert r_all_fail.status_code >= 500
        err_detail = r_all_fail.json()["detail"]
        assert fake_groq_tok not in err_detail and fake_gem_tok not in err_detail
        print(f"[PASS] Scenario 10b (All providers fail + secret redaction): {err_detail}")

        # Scenario 11: Manual provider selection does NOT silently switch
        with patch("app.llm_providers.requests.post", side_effect=mock_groq_429_gemini_ok):
            r_manual = client.post("/ask", json={"question": "What is Voc?", "provider": "groq", "local_only": False})
        assert r_manual.status_code == 429
        print("[PASS] Scenario 11 (Manual provider): Groq failure returned HTTP 429 without falling back.")

        # Scenario 12: Local-only privacy mode blocks cloud calls completely
        r_priv_block = client.post("/ask", json={"question": "What is Voc?", "provider": "groq", "local_only": True})
        assert r_priv_block.status_code == 403

        called_urls: list[str] = []

        def mock_local_only_tracker(url, **kwargs):
            called_urls.append(url)
            if "127.0.0.1:11434" in url:
                raise requests.ConnectionError("Ollama down")
            raise AssertionError(f"Cloud URL called in local-only mode: {url}")

        with patch("app.llm_providers.requests.post", side_effect=mock_local_only_tracker):
            r_priv_down = client.post("/ask", json={"question": "What is Voc?", "provider": "auto", "local_only": True})
        assert r_priv_down.status_code == 503
        assert all("127.0.0.1:11434" in u for u in called_urls)
        print("[PASS] Scenario 12 (Local-only privacy): Cloud blocked (403) and auto never calls cloud when Ollama fails.")


if __name__ == "__main__":
    main()
