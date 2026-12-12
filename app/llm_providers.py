"""Standalone LLM provider clients for Groq, Google Gemini, Ollama, and Claude.

Keeping provider-specific HTTP/SDK calls isolated here separates transport
details and error classification from the core RAG pipeline.
"""

from contextvars import ContextVar

import anthropic
import requests

# Enforced at the provider boundary: when True, no external cloud API may run.
CLOUD_BLOCKED: ContextVar[bool] = ContextVar("cloud_blocked", default=False)


class ProviderCallError(Exception):
    """Raised by a provider call with HTTP status and retryability metadata."""

    def __init__(self, message: str, status_code: int = 502, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable


def _guard_cloud(provider: str) -> None:
    """Block any cloud call if local-only privacy mode is active."""
    if CLOUD_BLOCKED.get() and provider != "ollama":
        raise ProviderCallError(
            "Local-only privacy mode blocked a cloud provider call.",
            status_code=403,
            retryable=False,
        )


def check_ollama_status(base_url: str, model_name: str, timeout: float = 2.0) -> tuple[bool, bool]:
    """Check whether Ollama is reachable locally and whether `model_name` is pulled."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return False, False
        models = resp.json().get("models") or []
        available_names = {str(m.get("name", "")) for m in models}
        model_ready = model_name in available_names or f"{model_name}:latest" in available_names
        return True, model_ready
    except (requests.RequestException, ValueError):
        return False, False


def _extract_http_error_message(resp: requests.Response) -> str:
    """Extract a readable error description from a JSON or plain-text HTTP error."""
    try:
        payload = resp.json()
        err = payload.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or payload)
        if err:
            return str(err)
    except ValueError:
        pass
    return resp.text[:300] or f"HTTP {resp.status_code}"


def _classify_http_error(resp: requests.Response, provider_label: str, env_var: str) -> None:
    """Raise ProviderCallError with accurate status_code and retryability."""
    if resp.status_code < 400:
        return

    detail = _extract_http_error_message(resp)
    lower_detail = detail.lower()

    if resp.status_code in (401, 403) or (
        resp.status_code == 400 and ("api key" in lower_detail or "api_key" in lower_detail)
    ):
        raise ProviderCallError(
            f"Invalid {provider_label} API credentials. Verify {env_var} in .env.",
            status_code=401,
            retryable=False,
        )
    if resp.status_code == 429:
        raise ProviderCallError(
            f"{provider_label} rate limit exceeded (HTTP 429).",
            status_code=429,
            retryable=False,
        )
    if resp.status_code == 404 or ("model" in lower_detail and "not found" in lower_detail):
        raise ProviderCallError(
            f"{provider_label} model unavailable ({resp.status_code}): {detail}",
            status_code=503,
            retryable=False,
        )
    if resp.status_code >= 500 or resp.status_code == 408:
        raise ProviderCallError(
            f"{provider_label} server error (HTTP {resp.status_code}): {detail}",
            status_code=502,
            retryable=True,
        )
    raise ProviderCallError(
        f"{provider_label} returned HTTP {resp.status_code}: {detail}",
        status_code=502,
        retryable=False,
    )


def call_groq(
    user_prompt: str,
    system_prompt: str,
    api_key: str,
    model: str,
    timeout_seconds: int,
) -> str:
    """Generate an answer using Groq's OpenAI-compatible chat completions API."""
    _guard_cloud("groq")
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_seconds,
        )
    except requests.Timeout as exc:
        raise ProviderCallError(
            f"Groq request timed out after {timeout_seconds}s.",
            status_code=504,
            retryable=True,
        ) from exc
    except requests.RequestException as exc:
        raise ProviderCallError(
            f"Could not connect to Groq API: {exc}",
            status_code=502,
            retryable=True,
        ) from exc

    _classify_http_error(resp, "Groq", "GROQ_API_KEY")
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("message") or {}).get("content", "")).strip()


def call_gemini(
    user_prompt: str,
    system_prompt: str,
    api_key: str,
    model: str,
    timeout_seconds: int,
) -> str:
    """Generate an answer using the Google Gemini REST API."""
    _guard_cloud("gemini")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
    }
    try:
        resp = requests.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=timeout_seconds,
        )
    except requests.Timeout as exc:
        raise ProviderCallError(
            f"Gemini request timed out after {timeout_seconds}s.",
            status_code=504,
            retryable=True,
        ) from exc
    except requests.RequestException as exc:
        raise ProviderCallError(
            f"Could not connect to Gemini API: {exc}",
            status_code=502,
            retryable=True,
        ) from exc

    _classify_http_error(resp, "Gemini", "GEMINI_API_KEY")
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()


def call_ollama(
    user_prompt: str,
    system_prompt: str,
    base_url: str,
    model: str,
    timeout_seconds: int,
    num_gpu: int = -1,
) -> str:
    """Generate an answer locally using Ollama's HTTP /api/chat endpoint.

    When `num_gpu < 0` (auto) and Ollama fails with a CUDA/GPU kernel error,
    this retries once with `num_gpu=0` (CPU inference) so local generation
    still succeeds on systems with older GPU drivers.
    """
    url = f"{base_url.rstrip('/')}/api/chat"

    def _send(gpu_layers: int) -> requests.Response:
        options: dict[str, object] = {"temperature": 0.0}
        if gpu_layers >= 0:
            options["num_gpu"] = gpu_layers
        payload = {
            "model": model,
            "stream": False,
            "options": options,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            return requests.post(url, json=payload, timeout=timeout_seconds)
        except requests.Timeout as exc:
            raise ProviderCallError(
                f"Ollama request timed out after {timeout_seconds}s.",
                status_code=504,
                retryable=True,
            ) from exc
        except requests.RequestException as exc:
            raise ProviderCallError(
                f"Could not reach local Ollama at {base_url}. Ensure Ollama is running ('ollama serve').",
                status_code=503,
                retryable=True,
            ) from exc

    resp = _send(num_gpu)
    if resp.status_code >= 500 and num_gpu < 0:
        err_text = _extract_http_error_message(resp).lower()
        if "cuda" in err_text or "kernel" in err_text or "gpu" in err_text:
            resp = _send(0)

    if resp.status_code == 404:
        raise ProviderCallError(
            f"Local Ollama model '{model}' is not installed. Run 'ollama pull {model}'.",
            status_code=503,
            retryable=False,
        )
    if resp.status_code >= 500:
        raise ProviderCallError(
            f"Ollama server error (HTTP {resp.status_code}): {_extract_http_error_message(resp)}",
            status_code=502,
            retryable=True,
        )
    if resp.status_code >= 400:
        raise ProviderCallError(
            f"Ollama returned HTTP {resp.status_code}: {_extract_http_error_message(resp)}",
            status_code=502,
            retryable=False,
        )

    data = resp.json()
    message = data.get("message") or {}
    return str(message.get("content", "")).strip()


def call_claude(
    user_prompt: str,
    system_prompt: str,
    api_key: str,
    model: str,
    client: anthropic.Anthropic | None = None,
) -> str:
    """Generate an answer using Anthropic Claude (optional provider)."""
    _guard_cloud("claude")
    active_client = client or anthropic.Anthropic(api_key=api_key)
    try:
        response = active_client.messages.create(
            model=model,
            max_tokens=1024,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
    except anthropic.AuthenticationError as exc:
        raise ProviderCallError(
            "Invalid Anthropic API credentials. Verify ANTHROPIC_API_KEY in .env.",
            status_code=401,
            retryable=False,
        ) from exc
    except anthropic.RateLimitError as exc:
        raise ProviderCallError(
            "Anthropic rate limit exceeded (HTTP 429).",
            status_code=429,
            retryable=False,
        ) from exc
    except anthropic.APITimeoutError as exc:
        raise ProviderCallError(
            "Anthropic API request timed out.",
            status_code=504,
            retryable=True,
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise ProviderCallError(
            "Could not connect to Anthropic API.",
            status_code=502,
            retryable=True,
        ) from exc
    except anthropic.APIStatusError as exc:
        raise ProviderCallError(
            f"Anthropic API error (HTTP {exc.status_code}): {exc}",
            status_code=502,
            retryable=exc.status_code >= 500,
        ) from exc
    except anthropic.APIError as exc:
        raise ProviderCallError(
            f"Anthropic API error: {exc}",
            status_code=502,
            retryable=False,
        ) from exc

    answer_parts = [
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ]
    return "\n".join(answer_parts).strip()
