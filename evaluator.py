import base64
import hashlib
import json
import math
import os
import platform
import random
import re
import socket
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from google import genai
from google.genai import types
from generator import generate_dataset, generate_stratified_dataset
from validator import validate_single_task, validate_dataset


SUPPORTED_PROVIDERS = {"auto", "gemini", "groq", "zai", "mistral", "cloudflare"}
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def wilson_confidence_interval(passed: int, total: int, z: float = 1.96) -> list[float]:
    """Computes the 95% Wilson score confidence interval (in %) for binomial accuracy."""
    if total == 0:
        return [0.0, 0.0]
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    low = max(0.0, (center - margin) / denom) * 100.0
    high = min(1.0, (center + margin) / denom) * 100.0
    return [round(low, 2), round(high, 2)]


def _compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_strict_json_prompt(question: str) -> str:
    """Wraps a benchmark question with strict single-key JSON output instructions."""
    return (
        f"{question}\n"
        'Respond ONLY with a valid JSON object containing the single key "answer": '
        '{"answer": "<value>"}. Do not include markdown fences, commentary, or extra keys.'
    )


def parse_strict_json_answer(raw_text: str) -> tuple[str | int | None, bool, str | None]:
    """
    Strictly enforces JSON-only responses with exact schema {"answer": <scalar>}:
    - Rejects plain-text responses (no fallback to unformatted prose)
    - Rejects JSON objects with missing or extra keys (must have exact key set {"answer"})
    - Rejects booleans, nulls, lists, and nested objects
    """
    if not raw_text or not raw_text.strip():
        return None, False, "Empty model output"

    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    fence_match = re.fullmatch(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate_json = fence_match.group(1).strip() if fence_match else cleaned

    if not (candidate_json.startswith("{") and candidate_json.endswith("}")):
        return None, False, "Non-JSON response rejected (expected strict JSON object)"

    try:
        json_obj = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        return None, False, f"Malformed JSON syntax: {exc.msg}"

    if not isinstance(json_obj, dict):
        return None, False, "JSON root must be an object"

    keys = set(json_obj.keys())
    if keys != {"answer"}:
        return None, False, f"Invalid JSON keys {sorted(keys)} (expected exact single key ['answer'])"

    val = json_obj["answer"]
    if isinstance(val, bool) or val is None or isinstance(val, (dict, list)):
        return None, False, f"Invalid scalar type '{type(val).__name__}' for 'answer'"

    return val, True, None


def normalize_answer(text: str, answer_type: str) -> tuple[str, bool, str | None]:
    scalar_val, used_json, parse_err = parse_strict_json_answer(text)
    if not used_json or scalar_val is None:
        return "", False, parse_err

    if answer_type == "integer":
        if isinstance(scalar_val, int):
            return str(scalar_val), True, None
        if isinstance(scalar_val, float):
            if scalar_val.is_integer():
                return str(int(scalar_val)), True, None
            return "", True, f"Non-integer float '{scalar_val}' rejected"

        s = str(scalar_val).strip()
        no_commas = re.sub(r"(?<=\d),(?=\d)", "", s)
        if not re.fullmatch(r"-?\d+", no_commas):
            all_nums = re.findall(r"-?\d+", no_commas)
            if len(all_nums) > 1:
                return "", True, f"Repeated or conflicting numbers ({all_nums}) in '{s}'"
            return "", True, f"Non-integer text '{s}' rejected for integer task"
        return no_commas, True, None

    norm_str = re.sub(r"[^\w\s-]", "", str(scalar_val)).strip().lower()
    if not norm_str:
        return "", True, "Empty string after normalization"
    return norm_str, True, None


def grade_response(predicted_raw: str, ground_truth: str, answer_type: str) -> tuple[bool, str, bool, str | None]:
    pred_norm, used_json, format_issue = normalize_answer(predicted_raw, answer_type)
    if not pred_norm:
        return False, "", used_json, format_issue

    if answer_type == "integer":
        gt_norm = re.sub(r"(?<=\d),(?=\d)", "", str(ground_truth).strip())
    else:
        gt_norm = re.sub(r"[^\w\s-]", "", str(ground_truth)).strip().lower()

    return pred_norm == gt_norm, pred_norm, used_json, None


def classify_outcome(
    passed: bool,
    predicted_raw: str,
    predicted_norm: str,
    format_issue: str | None = None,
    error_info: dict | None = None,
) -> tuple[str, str | None]:
    if error_info:
        return "api_failure", error_info.get("category", "API error")
    if passed:
        return "model_correct", None
    if format_issue or not predicted_norm:
        return "format_failure", format_issue or "Invalid answer format"
    return "model_mistake", "Wrong answer value"


def detect_provider(model_name: str, provider: str | None = None) -> str:
    """Resolves provider selection across ('auto', 'gemini', 'groq', 'zai', 'mistral', 'cloudflare')."""
    if provider is not None:
        normalized_p = provider.strip().lower()
        if normalized_p not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported provider '{provider}'. Expected one of {sorted(SUPPORTED_PROVIDERS)}.")
        if normalized_p != "auto":
            return normalized_p

    m = model_name.strip().lower()
    if m.startswith("zai/") or m.startswith("glm-"):
        return "zai"
    if m.startswith("mistral/"):
        return "mistral"
    if m.startswith("cloudflare/") or m.startswith("@cf/"):
        return "cloudflare"
    if m.startswith("groq/") or "/" in m:
        return "groq"
    return "gemini"


def _strip_provider_prefix(model_name: str, provider: str) -> str:
    lower = model_name.lower()
    if provider == "groq" and lower.startswith("groq/"):
        return model_name.split("/", 1)[1]
    if provider == "zai" and lower.startswith("zai/"):
        return model_name.split("/", 1)[1]
    if provider == "mistral" and lower.startswith("mistral/"):
        return model_name.split("/", 1)[1]
    if provider == "cloudflare" and lower.startswith("cloudflare/"):
        return model_name.split("/", 1)[1]
    if provider == "gemini" and lower.startswith("models/"):
        return model_name.split("/", 1)[1]
    return model_name


def verify_model_identity(requested_model: str, returned_model: str | None) -> tuple[str, bool]:
    """
    Strictly verifies whether the API returned the requested fixed model ID.
    Normalizes leading 'models/' or provider prefixes; never substitutes requested_model when missing.
    """
    req_clean = requested_model.strip().lower()
    for pref in ("groq/", "zai/", "mistral/", "cloudflare/", "models/"):
        if req_clean.startswith(pref):
            req_clean = req_clean[len(pref):]
    if req_clean.endswith("-latest"):
        req_base = req_clean[:-7]
    else:
        req_base = req_clean

    ret_raw = (returned_model or "").strip()
    if not ret_raw or ret_raw.upper() == "UNKNOWN":
        return "UNKNOWN", False

    ret_clean = ret_raw.lower()
    if ret_clean.startswith("models/"):
        ret_clean = ret_clean[len("models/"):]

    matched = (
        ret_clean == req_clean
        or ret_clean == req_base
        or ret_clean.startswith(req_base + "-")
        or ret_clean.startswith(req_base + ":")
        or req_base.endswith("/" + ret_clean)
    )
    return ret_raw, matched


def verify_live_provider_credentials_and_model(
    model_name: str, provider: str = "auto", timeout_sec: float = 15.0
) -> dict:
    resolved = detect_provider(model_name, provider)

    if resolved == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Live evaluation aborted: GEMINI_API_KEY environment variable is not set.")
        api_model = _strip_provider_prefix(model_name, "gemini")
        client = genai.Client(api_key=api_key, http_options={"timeout": int(timeout_sec * 1000)})
        try:
            info = client.models.get(model=api_model)
            return {
                "provider": "gemini",
                "model_requested": model_name,
                "registry_model_name": getattr(info, "name", api_model),
                "available": True,
            }
        except Exception as exc:
            raise RuntimeError(f"Live Gemini model '{model_name}' unavailable or invalid API key: {exc}") from exc

    if resolved == "zai":
        api_key = os.environ.get("ZAI_API_KEY")
        if not api_key:
            raise RuntimeError("Live evaluation aborted: ZAI_API_KEY environment variable is not set.")
        api_model = _strip_provider_prefix(model_name, "zai")
        return {
            "provider": "zai",
            "model_requested": model_name,
            "registry_model_name": api_model,
            "available": True,
        }

    if resolved == "mistral":
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("Live evaluation aborted: MISTRAL_API_KEY environment variable is not set.")
        api_model = _strip_provider_prefix(model_name, "mistral")
        req = urllib.request.Request(
            "https://api.mistral.ai/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "VisualTaskFactory/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            ids = {m.get("id") for m in payload.get("data", []) if isinstance(m, dict)}
            if ids and api_model not in ids:
                raise RuntimeError(f"Live Mistral model '{api_model}' not found in Mistral catalog: {sorted(ids)[:20]}")
            return {
                "provider": "mistral",
                "model_requested": model_name,
                "registry_model_name": api_model,
                "available": True,
            }
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Live Mistral pre-flight check failed: {exc}") from exc

    if resolved == "cloudflare":
        account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
        api_token = os.environ.get("CLOUDFLARE_API_TOKEN")
        if not account_id or not api_token:
            raise RuntimeError(
                "Live evaluation aborted: CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set."
            )
        api_model = _strip_provider_prefix(model_name, "cloudflare")
        return {
            "provider": "cloudflare",
            "model_requested": model_name,
            "registry_model_name": api_model,
            "available": True,
        }

    if resolved == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Live evaluation aborted: GROQ_API_KEY environment variable is not set.")
        api_model = _strip_provider_prefix(model_name, "groq")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "VisualTaskFactory/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            ids = {m.get("id") for m in payload.get("data", []) if isinstance(m, dict)}
            if ids and api_model not in ids:
                raise RuntimeError(f"Live Groq model '{api_model}' not found in Groq model catalog: {sorted(ids)}")
            return {
                "provider": "groq",
                "model_requested": model_name,
                "registry_model_name": api_model,
                "available": True,
            }
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Live Groq pre-flight check failed: {exc}") from exc

    raise ValueError(f"Unsupported provider: {resolved}")


def _is_transient_error(exc: Exception) -> tuple[bool, str, int | None]:
    if isinstance(exc, urllib.error.HTTPError):
        code = exc.code
        if code in TRANSIENT_HTTP_CODES:
            return True, f"HTTP_{code}_TRANSIENT", code
        return False, f"HTTP_{code}_PERMANENT", code
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True, "TIMEOUT_ERROR", None
    if isinstance(exc, urllib.error.URLError):
        reason_s = str(exc.reason).lower()
        if "timed out" in reason_s or "timeout" in reason_s:
            return True, "TIMEOUT_ERROR", None
        return True, "NETWORK_CONNECTION_ERROR", None

    msg = str(exc).lower()
    for code in TRANSIENT_HTTP_CODES:
        if str(code) in msg:
            return True, f"HTTP_{code}_TRANSIENT", code
    if "timed out" in msg or "timeout" in msg or "unavailable" in msg or "resource_exhausted" in msg:
        return True, "TRANSIENT_API_ERROR", None
    return False, "PERMANENT_API_ERROR", None


def _encode_image_b64(image_path: str) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


def _post_json_with_retry(
    url: str,
    payload: dict,
    headers: dict,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    backoff_base_sec: float = 1.5,
) -> tuple[dict, float, int]:
    body = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw_bytes = resp.read()
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            return json.loads(raw_bytes.decode("utf-8")), latency_ms, attempt
        except Exception as exc:
            last_exc = exc
            retryable, _, _ = _is_transient_error(exc)
            if not retryable or attempt >= max_retries:
                raise
            jitter = random.uniform(0.1, 0.6)
            time.sleep(backoff_base_sec * (2 ** (attempt - 1)) + jitter)

    assert last_exc is not None
    raise last_exc


def query_gemini(
    image_path: str,
    question: str,
    model_name: str = "gemini-3.5-flash-lite",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Adapter 1: Google Gemini Vision API with strict JSON mode & API-returned model identity check."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    api_model = _strip_provider_prefix(model_name, "gemini")
    client = genai.Client(api_key=api_key, http_options={"timeout": int(timeout_sec * 1000)})
    prompt = build_strict_json_prompt(question)
    img = Image.open(image_path)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=api_model,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=96,
                    response_mime_type="application/json",
                ),
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            usage = getattr(resp, "usage_metadata", None)
            returned_raw = getattr(resp, "model_version", None)
            returned_id, id_matched = verify_model_identity(model_name, returned_raw)
            return {
                "provider": "gemini",
                "model_requested": model_name,
                "model_returned": returned_id,
                "model_identity_verified": id_matched,
                "identity_verification_method": "API_RETURNED_MODEL_ID",
                "attempts": attempt,
                "text": resp.text.strip() if resp.text else "",
                "latency_ms": latency_ms,
                "token_usage": {
                    "input_tokens": getattr(usage, "prompt_token_count", None),
                    "output_tokens": getattr(usage, "candidates_token_count", None),
                },
                "error": None,
            }
        except Exception as exc:
            last_err = exc
            retryable, _, _ = _is_transient_error(exc)
            if not retryable or attempt >= max_retries:
                raise
            time.sleep(1.5 * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5))

    assert last_err is not None
    raise last_err


def query_zai(
    image_path: str,
    question: str,
    model_name: str = "zai/glm-4.6v-flash",
    timeout_sec: float = 45.0,
    max_retries: int = 3,
) -> dict:
    """Adapter 2: Z.AI Multimodal Vision API (OpenAI-compatible PaaS v4 endpoint)."""
    api_key = os.environ.get("ZAI_API_KEY")
    if not api_key:
        raise RuntimeError("ZAI_API_KEY environment variable is not set.")

    api_model = _strip_provider_prefix(model_name, "zai")
    b64 = _encode_image_b64(image_path)
    payload = {
        "model": api_model,
        "messages": [
            {
                "role": "system",
                "content": 'Output ONLY raw JSON: {"answer": "<value>"}. No explanation, no markdown, no extra keys.',
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": build_strict_json_prompt(question)},
                ],
            },
        ],
        "max_tokens": 512,
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept-Language": "en-US,en",
        "User-Agent": "VisualTaskFactory/1.0",
    }

    data, latency_ms, attempts = _post_json_with_retry(
        "https://api.z.ai/api/paas/v4/chat/completions",
        payload=payload,
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    text = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage", {})
    returned_id, id_matched = verify_model_identity(model_name, data.get("model"))
    return {
        "provider": "zai",
        "model_requested": model_name,
        "model_returned": returned_id,
        "model_identity_verified": id_matched,
        "identity_verification_method": "API_RETURNED_MODEL_ID",
        "attempts": attempts,
        "text": text,
        "latency_ms": latency_ms,
        "token_usage": {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        },
        "error": None,
    }


def query_mistral(
    image_path: str,
    question: str,
    model_name: str = "mistral/mistral-small-latest",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Adapter 3: Mistral AI Vision API (OpenAI-compatible chat completions)."""
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY environment variable is not set.")

    api_model = _strip_provider_prefix(model_name, "mistral")
    b64 = _encode_image_b64(image_path)
    payload = {
        "model": api_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_strict_json_prompt(question)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 96,
        "temperature": 0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "VisualTaskFactory/1.0",
    }

    data, latency_ms, attempts = _post_json_with_retry(
        "https://api.mistral.ai/v1/chat/completions",
        payload=payload,
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    text = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage", {})
    returned_id, id_matched = verify_model_identity(model_name, data.get("model"))
    return {
        "provider": "mistral",
        "model_requested": model_name,
        "model_returned": returned_id,
        "model_identity_verified": id_matched,
        "identity_verification_method": "API_RETURNED_MODEL_ID",
        "attempts": attempts,
        "text": text,
        "latency_ms": latency_ms,
        "token_usage": {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        },
        "error": None,
    }


def query_cloudflare(
    image_path: str,
    question: str,
    model_name: str = "cloudflare/@cf/meta/llama-3.2-11b-vision-instruct",
    timeout_sec: float = 45.0,
    max_retries: int = 3,
) -> dict:
    """
    Adapter 4: Cloudflare Workers AI Native Vision API (/ai/run/).
    NOTE: Cloudflare's native /ai/run/{model} endpoint does not echo a model ID in its JSON body;
    identification is endpoint-URL-based and explicitly recorded as ENDPOINT_URL_BASED (not API-returned).
    """
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN environment variables must be set.")

    api_model = _strip_provider_prefix(model_name, "cloudflare")
    img_bytes = list(Path(image_path).read_bytes())
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{api_model}"
    payload = {
        "prompt": build_strict_json_prompt(question),
        "image": img_bytes,
        "max_tokens": 96,
    }
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "User-Agent": "VisualTaskFactory/1.0",
    }

    data, latency_ms, attempts = _post_json_with_retry(
        url,
        payload=payload,
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    result_obj = data.get("result", {}) if isinstance(data, dict) else {}
    raw_resp = result_obj.get("response")
    text = json.dumps(raw_resp) if isinstance(raw_resp, (dict, list)) else str(raw_resp or "").strip()
    usage = result_obj.get("usage", {}) if isinstance(result_obj, dict) else {}
    return {
        "provider": "cloudflare",
        "model_requested": model_name,
        "model_returned": f"endpoint:{api_model}",
        "model_identity_verified": False,
        "identity_verification_method": "ENDPOINT_URL_BASED",
        "attempts": attempts,
        "text": text,
        "latency_ms": latency_ms,
        "token_usage": {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        },
        "error": None,
    }


def query_groq(
    image_path: str,
    question: str,
    model_name: str = "meta-llama/llama-4-scout-17b-16e-instruct",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Adapter 5: Groq Cloud Multimodal API."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")

    api_model = _strip_provider_prefix(model_name, "groq")
    b64 = _encode_image_b64(image_path)
    payload = {
        "model": api_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_strict_json_prompt(question)},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 96,
        "temperature": 0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "VisualTaskFactory/1.0",
    }

    data, latency_ms, attempts = _post_json_with_retry(
        "https://api.groq.com/openai/v1/chat/completions",
        payload=payload,
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    returned_id, id_matched = verify_model_identity(model_name, data.get("model"))
    return {
        "provider": "groq",
        "model_requested": model_name,
        "model_returned": returned_id,
        "model_identity_verified": id_matched,
        "identity_verification_method": "API_RETURNED_MODEL_ID",
        "attempts": attempts,
        "text": text,
        "latency_ms": latency_ms,
        "token_usage": {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        },
        "error": None,
    }


def query_multimodal_model(
    image_path: str,
    question: str,
    model_name: str,
    provider: str = "auto",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Unified provider dispatcher across Google Gemini, Z.AI, Cloudflare Workers AI, Mistral AI, and Groq."""
    resolved = detect_provider(model_name, provider)
    if resolved == "gemini":
        return query_gemini(image_path, question, model_name=model_name, timeout_sec=timeout_sec, max_retries=max_retries)
    if resolved == "zai":
        return query_zai(image_path, question, model_name=model_name, timeout_sec=max(timeout_sec, 45.0), max_retries=max_retries)
    if resolved == "mistral":
        return query_mistral(image_path, question, model_name=model_name, timeout_sec=timeout_sec, max_retries=max_retries)
    if resolved == "cloudflare":
        return query_cloudflare(image_path, question, model_name=model_name, timeout_sec=max(timeout_sec, 45.0), max_retries=max_retries)
    if resolved == "groq":
        return query_groq(image_path, question, model_name=model_name, timeout_sec=timeout_sec, max_retries=max_retries)
    raise ValueError(f"Unrecognized resolved provider: {resolved}")


def preflight_single_image_test(models: list[str], manifest_path: str = "live_scale_105/run_1_seed_42/manifest.json") -> list[dict]:
    """Tests each candidate model on 1 image before spending quota on a full benchmark run."""
    m_path = Path(manifest_path)
    if not m_path.exists():
        fallback = Path("live_scale_45/run_1_seed_42/manifest.json")
        if fallback.exists():
            m_path = fallback
        else:
            m_path.parent.mkdir(parents=True, exist_ok=True)
            generate_stratified_dataset(easy_count=35, medium_count=35, hard_count=35, output_dir=str(m_path.parent), seed=42)

    with open(m_path, "r", encoding="utf-8") as f:
        sample = json.load(f)[0]
    checks = []
    for m in models:
        try:
            res = query_multimodal_model(sample["image_path"], sample["question"], model_name=m, max_retries=1)
            checks.append({
                "model_requested": m,
                "ok": bool(res["text"]),
                "identity_verification_method": res.get("identity_verification_method"),
                "model_returned": res["model_returned"],
                "raw_text": res["text"],
                "latency_ms": res["latency_ms"],
                "error": None,
            })
        except Exception as exc:
            checks.append({
                "model_requested": m,
                "ok": False,
                "identity_verification_method": "FAILED",
                "model_returned": "UNKNOWN",
                "raw_text": "",
                "latency_ms": 0.0,
                "error": str(exc),
            })
    return checks


def simulate_model_response(task: dict, model_name: str = "offline-simulated-baseline") -> dict:
    """Offline deterministic baseline simulator emitting strict single-key JSON responses."""
    rng = random.Random(f"{task['task_id']}:{model_name}")
    base_prob = {"easy": 0.94, "medium": 0.81, "hard": 0.66}[task["difficulty"]]
    type_offset = {"bar_chart": 0.03, "shape_counting": -0.02, "table_lookup": -0.01}.get(task["task_type"], 0.0)
    acc_prob = max(0.05, min(0.99, base_prob + type_offset))

    latency_ms = round(rng.uniform(320.0, 980.0), 1)
    tokens = {"input_tokens": rng.randint(420, 680), "output_tokens": rng.randint(6, 12)}

    if rng.random() < acc_prob:
        ans = int(task["ground_truth"]) if task["answer_type"] == "integer" else task["ground_truth"]
    elif task["answer_type"] == "integer":
        gt_int = int(task["ground_truth"])
        ans = max(0, gt_int + rng.choice([-2, -1, 1, 2]))
    else:
        labels = task.get("metadata", {}).get("labels", ["Alpha", "Beta"])
        wrong_choices = [lbl for lbl in labels if lbl != task["ground_truth"]]
        ans = rng.choice(wrong_choices) if wrong_choices else "Unknown"

    return {
        "provider": "offline_simulation",
        "model_requested": model_name,
        "model_returned": "OFFLINE_SIMULATED_BASELINE",
        "model_identity_verified": True,
        "identity_verification_method": "OFFLINE_SIMULATION",
        "attempts": 1,
        "text": json.dumps({"answer": ans}),
        "latency_ms": latency_ms,
        "token_usage": tokens,
        "error": None,
    }


def evaluate_dataset(
    manifest_path: str = "generated_tasks/manifest.json",
    report_path: str = "generated_tasks/eval_report.json",
    model_name: str = "gemini-3.5-flash-lite",
    provider: str = "auto",
    dry_run: bool = False,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    auto_generate_count: int = 9,
    verify_registry: bool = True,
    request_delay_sec: float | None = None,
) -> dict:
    m_path = Path(manifest_path)
    if not m_path.exists():
        m_path.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset(count=auto_generate_count, difficulty="hard", output_dir=str(m_path.parent), seed=42)
        validate_dataset(manifest_path=str(m_path), report_path=str(m_path.parent / "validation_report.json"))

    preflight_info = None
    if not dry_run:
        if verify_registry:
            preflight_info = verify_live_provider_credentials_and_model(
                model_name=model_name, provider=provider, timeout_sec=min(15.0, timeout_sec)
            )
        else:
            resolved_p = detect_provider(model_name, provider)
            if resolved_p == "cloudflare":
                if not os.environ.get("CLOUDFLARE_ACCOUNT_ID") or not os.environ.get("CLOUDFLARE_API_TOKEN"):
                    raise RuntimeError("Live evaluation aborted: CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set.")
            else:
                key_map = {
                    "gemini": "GEMINI_API_KEY",
                    "zai": "ZAI_API_KEY",
                    "groq": "GROQ_API_KEY",
                    "mistral": "MISTRAL_API_KEY",
                }
                if not os.environ.get(key_map[resolved_p]):
                    raise RuntimeError(f"Live evaluation aborted: {key_map[resolved_p]} is not set.")

    manifest_sha256 = _compute_file_sha256(str(m_path))
    with open(m_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    generated_count = len(tasks)
    resolved_provider = detect_provider(model_name, provider) if not dry_run else "offline_simulation"
    evaluation_type = "OFFLINE_SIMULATED_BASELINE" if dry_run else "LIVE_FRONTIER_MODEL_EVALUATION"
    run_timestamp = datetime.now(timezone.utc).isoformat()
    run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{manifest_sha256[:8]}"

    results = []
    quarantined_invalid_tasks = []
    unverified_identity_tasks = []
    by_type = {}
    by_difficulty = {}
    by_returned_model = {}
    api_failure_breakdown = {}
    format_failure_breakdown = {}
    model_mistake_breakdown = {}
    latencies = []
    total_input_tokens = 0
    total_output_tokens = 0
    api_error_count = 0
    format_error_count = 0
    model_mistake_count = 0
    strict_json_compliant_count = 0
    identity_mismatch_count = 0
    returned_models = set()
    verification_methods = set()

    for task in tasks:
        verdict = validate_single_task(task)
        if not verdict["valid"]:
            quarantined_invalid_tasks.append(verdict)
            continue

        t_type = task["task_type"]
        diff = task["difficulty"]
        by_type.setdefault(t_type, {"total": 0, "answered": 0, "api_errors": 0, "format_errors": 0, "passed": 0})
        by_type[t_type]["total"] += 1
        by_difficulty.setdefault(diff, {"total": 0, "answered": 0, "api_errors": 0, "format_errors": 0, "passed": 0})
        by_difficulty[diff]["total"] += 1

        if dry_run:
            call_res = simulate_model_response(task, model_name="offline-simulated-baseline")
        else:
            try:
                call_res = query_multimodal_model(
                    task["image_path"],
                    task["question"],
                    model_name=model_name,
                    provider=provider,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                )
            except RuntimeError:
                raise
            except Exception as exc:
                _, err_cat, status_code = _is_transient_error(exc)
                call_res = {
                    "provider": resolved_provider,
                    "model_requested": model_name,
                    "model_returned": "UNKNOWN",
                    "model_identity_verified": False,
                    "identity_verification_method": "FAILED",
                    "attempts": max_retries,
                    "text": "",
                    "latency_ms": 0.0,
                    "token_usage": {"input_tokens": None, "output_tokens": None},
                    "error": {
                        "category": err_cat,
                        "http_status": status_code,
                        "message": str(exc),
                    },
                }
            default_delay = 1.5 if resolved_provider in ("zai", "mistral", "cloudflare") else (2.5 if resolved_provider == "groq" else 4.2)
            delay = request_delay_sec if request_delay_sec is not None else default_delay
            time.sleep(delay)

        err_obj = call_res.get("error")
        if isinstance(err_obj, str):
            err_obj = {"category": "API_ERROR", "http_status": None, "message": err_obj}

        returned_model_val = (call_res.get("model_returned") or "UNKNOWN").strip() or "UNKNOWN"
        ver_method = call_res.get("identity_verification_method", "API_RETURNED_MODEL_ID")
        verification_methods.add(ver_method)
        id_verified = bool(call_res.get("model_identity_verified", False)) and returned_model_val.upper() != "UNKNOWN"

        if err_obj is None and ver_method == "API_RETURNED_MODEL_ID" and not id_verified:
            identity_mismatch_count += 1
            unverified_identity_tasks.append({
                "task_id": task["task_id"],
                "model_requested": model_name,
                "model_returned": returned_model_val,
                "raw_output_discarded": call_res["text"],
            })
            err_obj = {
                "category": "UNVERIFIED_MODEL_IDENTITY",
                "http_status": None,
                "message": f"Requested '{model_name}', but API returned unverified model '{returned_model_val}'",
            }

        if err_obj is None:
            returned_models.add(returned_model_val)
            latencies.append(call_res["latency_ms"])
            by_type[t_type]["answered"] += 1
            by_difficulty[diff]["answered"] += 1
            by_returned_model.setdefault(
                returned_model_val, {"total": 0, "passed": 0, "visual_mistakes": 0, "format_errors": 0}
            )
            by_returned_model[returned_model_val]["total"] += 1
        else:
            api_error_count += 1
            by_type[t_type]["api_errors"] += 1
            by_difficulty[diff]["api_errors"] += 1

        in_tok = call_res["token_usage"].get("input_tokens") or 0
        out_tok = call_res["token_usage"].get("output_tokens") or 0
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        if err_obj is None:
            passed, norm_pred, used_json, format_issue = grade_response(
                call_res["text"], task["ground_truth"], task["answer_type"]
            )
            if used_json:
                strict_json_compliant_count += 1
        else:
            passed, norm_pred, used_json, format_issue = False, "", False, None

        outcome_group, failure_reason = classify_outcome(passed, call_res["text"], norm_pred, format_issue, err_obj)

        if outcome_group == "model_correct":
            by_type[t_type]["passed"] += 1
            by_difficulty[diff]["passed"] += 1
            by_returned_model[returned_model_val]["passed"] += 1
        elif outcome_group == "api_failure":
            cat = failure_reason or "API_ERROR"
            api_failure_breakdown[cat] = api_failure_breakdown.get(cat, 0) + 1
        elif outcome_group == "format_failure":
            format_error_count += 1
            by_type[t_type]["format_errors"] += 1
            by_difficulty[diff]["format_errors"] += 1
            by_returned_model[returned_model_val]["format_errors"] += 1
            cat = failure_reason or "Invalid JSON answer format"
            format_failure_breakdown[cat] = format_failure_breakdown.get(cat, 0) + 1
        elif outcome_group == "model_mistake":
            model_mistake_count += 1
            by_returned_model[returned_model_val]["visual_mistakes"] += 1
            cat = failure_reason or "Wrong answer value"
            model_mistake_breakdown[cat] = model_mistake_breakdown.get(cat, 0) + 1

        results.append({
            "task_id": task["task_id"],
            "task_type": t_type,
            "difficulty": diff,
            "provider_requested": provider,
            "provider": call_res["provider"],
            "model_requested": call_res.get("model_requested", model_name),
            "model_returned": returned_model_val,
            "model_identity_verified": id_verified,
            "identity_verification_method": ver_method,
            "attempts": call_res.get("attempts", 1),
            "question": task["question"],
            "ground_truth": task["ground_truth"],
            "model_raw_output": call_res["text"],
            "parsed_strict_json": used_json,
            "parse_note": format_issue,
            "model_normalized": norm_pred,
            "latency_ms": call_res["latency_ms"],
            "token_usage": call_res["token_usage"],
            "outcome_group": outcome_group,
            "failure_category": failure_reason,
            "api_error_detail": err_obj,
            "passed": passed,
            "score": 1.0 if passed else 0.0,
        })

    total = len(results)
    answered_count = total - api_error_count
    passed_count = sum(1 for r in results if r["passed"])
    format_compliant_count = passed_count + model_mistake_count

    if dry_run:
        identity_status = "OFFLINE_SIMULATION"
    elif answered_count == 0:
        identity_status = "UNVERIFIED_QUARANTINED"
    elif "ENDPOINT_URL_BASED" in verification_methods:
        identity_status = "ENDPOINT_IDENTIFIED"
    else:
        identity_status = "VERIFIED"

    verified_model_accuracy = round((passed_count / answered_count) * 100, 2) if answered_count else None
    verified_model_ci = wilson_confidence_interval(passed_count, answered_count) if answered_count else None
    format_compliant_accuracy = round((passed_count / format_compliant_count) * 100, 2) if format_compliant_count else None
    end_to_end_accuracy = round((passed_count / total) * 100, 2) if total else 0.0
    end_to_end_ci = wilson_confidence_interval(passed_count, total)
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    for stats in by_type.values():
        stats["answered_accuracy_pct"] = round((stats["passed"] / stats["answered"]) * 100, 2) if stats["answered"] else None
        stats["answered_ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["answered"]) if stats["answered"] else None
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2) if stats["total"] else 0.0
        stats["ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["total"])

    for stats in by_difficulty.values():
        stats["answered_accuracy_pct"] = round((stats["passed"] / stats["answered"]) * 100, 2) if stats["answered"] else None
        stats["answered_ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["answered"]) if stats["answered"] else None
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2) if stats["total"] else 0.0
        stats["ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["total"])

    for m_stats in by_returned_model.values():
        m_stats["end_to_end_accuracy_pct"] = round((m_stats["passed"] / m_stats["total"]) * 100, 2) if m_stats["total"] else 0.0
        fc = m_stats["passed"] + m_stats["visual_mistakes"]
        m_stats["format_compliant_accuracy_pct"] = round((m_stats["passed"] / fc) * 100, 2) if fc else None

    report = {
        "evaluation_type": evaluation_type,
        "reproducibility_metadata": {
            "run_id": run_id,
            "utc_timestamp": run_timestamp,
            "manifest_path": str(m_path),
            "manifest_sha256": manifest_sha256,
            "mode": "offline_simulation" if dry_run else "live_api",
            "preflight_registry_check": preflight_info,
            "timeout_sec": timeout_sec,
            "max_retries": max_retries,
            "temperature": 0.0,
            "python_version": platform.python_version(),
        },
        "provider_requested": provider,
        "provider": resolved_provider,
        "model_requested": "offline-simulated-baseline" if dry_run else model_name,
        "models_returned_by_api": sorted(returned_models),
        "model_identity_status": identity_status,
        "identity_verification_methods": sorted(verification_methods),
        "model_identity_mismatches": identity_mismatch_count,
        "unverified_identity_tasks": unverified_identity_tasks,
        "strict_json_compliance_pct": round((strict_json_compliant_count / answered_count) * 100, 2) if answered_count else 0.0,
        "sample_tier": "large_scale_benchmark" if total >= 100 else "bounded_smoke_benchmark",
        "pipeline_funnel": {
            "1_tasks_generated": generated_count,
            "2_tasks_validated": total,
            "2b_tasks_quarantined_invalid": len(quarantined_invalid_tasks),
            "3_tasks_evaluated_by_model": answered_count,
            "3b_api_or_identity_failures": api_error_count,
            "4a_model_correct": passed_count,
            "4b_model_incorrect_visual_mistake": model_mistake_count,
            "4c_model_incorrect_format_failure": format_error_count,
        },
        "total_tasks_generated": generated_count,
        "total_tasks": total,
        "quarantined_count": len(quarantined_invalid_tasks),
        "quarantined_invalid_tasks": quarantined_invalid_tasks,
        "reliability_summary": {
            "valid_model_responses": answered_count,
            "model_correct": passed_count,
            "model_visual_mistakes": model_mistake_count,
            "format_compliance_failures": format_error_count,
            "api_or_identity_failures": api_error_count,
            "answered_only_accuracy_pct": verified_model_accuracy if verified_model_accuracy is not None else 0.0,
            "answered_only_ci_95_pct": verified_model_ci if verified_model_ci is not None else [0.0, 0.0],
            "verified_model_accuracy_pct": verified_model_accuracy,
            "verified_model_ci_95_pct": verified_model_ci,
            "format_compliant_accuracy_pct": format_compliant_accuracy,
            "end_to_end_accuracy_pct": end_to_end_accuracy,
            "end_to_end_ci_95_pct": end_to_end_ci,
        },
        "passed_tasks": passed_count,
        "failed_tasks": total - passed_count,
        "api_errors": api_error_count,
        "format_errors": format_error_count,
        "overall_accuracy_pct": end_to_end_accuracy,
        "overall_ci_95_pct": end_to_end_ci,
        "avg_latency_ms": avg_latency,
        "total_token_usage": {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens},
        "accuracy_by_task_type": by_type,
        "accuracy_by_difficulty": by_difficulty,
        "accuracy_by_returned_model": by_returned_model,
        "api_failure_analysis": api_failure_breakdown,
        "format_failure_analysis": format_failure_breakdown,
        "model_mistake_analysis": model_mistake_breakdown,
        "detailed_results": results,
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def evaluate_multiseed(
    seeds: list[int] | None = None,
    easy_per_seed: int = 50,
    medium_per_seed: int = 60,
    hard_per_seed: int = 90,
    output_dir: str = "multiseed_benchmark",
    report_path: str = "submission_artifacts/multiseed_statistical_report.json",
    model_name: str = "offline-simulated-baseline",
    dry_run: bool = True,
) -> dict:
    target_seeds = seeds or [42, 101, 202]
    per_seed_summaries = []
    agg_passed = 0
    agg_generated = 0
    agg_total = 0
    agg_quarantined = 0
    agg_by_type = {}
    agg_by_diff = {}

    for s in target_seeds:
        seed_dir = Path(output_dir) / f"seed_{s}"
        generate_stratified_dataset(
            easy_count=easy_per_seed,
            medium_count=medium_per_seed,
            hard_count=hard_per_seed,
            output_dir=str(seed_dir),
            seed=s,
        )
        rep = evaluate_dataset(
            manifest_path=str(seed_dir / "manifest.json"),
            report_path=str(seed_dir / f"eval_seed_{s}.json"),
            model_name=model_name,
            dry_run=dry_run,
        )
        print(f"Seed {s}: evaluated={rep['total_tasks']}, quarantined={rep['quarantined_count']}")

        seed_generated = rep.get("total_tasks_generated", rep["total_tasks"] + rep["quarantined_count"])
        per_seed_summaries.append({
            "seed": s,
            "run_id": rep["reproducibility_metadata"]["run_id"],
            "manifest_sha256": rep["reproducibility_metadata"]["manifest_sha256"],
            "total_tasks_generated": seed_generated,
            "total_tasks": rep["total_tasks"],
            "quarantined_count": rep["quarantined_count"],
            "passed_tasks": rep["passed_tasks"],
            "overall_accuracy_pct": rep["overall_accuracy_pct"],
            "overall_ci_95_pct": rep["overall_ci_95_pct"],
            "by_task_type": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_task_type"].items()},
            "by_difficulty": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_difficulty"].items()},
        })
        agg_generated += seed_generated
        agg_passed += rep["passed_tasks"]
        agg_total += rep["total_tasks"]
        agg_quarantined += rep["quarantined_count"]

        for k, v in rep["accuracy_by_task_type"].items():
            agg_by_type.setdefault(k, {"passed": 0, "total": 0, "seed_accs": []})
            agg_by_type[k]["passed"] += v["passed"]
            agg_by_type[k]["total"] += v["total"]
            agg_by_type[k]["seed_accs"].append(v["accuracy_pct"])

        for k, v in rep["accuracy_by_difficulty"].items():
            agg_by_diff.setdefault(k, {"passed": 0, "total": 0, "seed_accs": []})
            agg_by_diff[k]["passed"] += v["passed"]
            agg_by_diff[k]["total"] += v["total"]
            agg_by_diff[k]["seed_accs"].append(v["accuracy_pct"])

    seed_accs = [r["overall_accuracy_pct"] for r in per_seed_summaries]
    mean_acc = round(statistics.mean(seed_accs), 2)
    std_acc = round(statistics.stdev(seed_accs), 2) if len(seed_accs) > 1 else None

    type_summary = {
        k: {
            "total_tasks": d["total"],
            "passed_tasks": d["passed"],
            "mean_accuracy_pct": round(statistics.mean(d["seed_accs"]), 2),
            "std_dev_pct": round(statistics.stdev(d["seed_accs"]), 2) if len(d["seed_accs"]) > 1 else None,
            "pooled_ci_95_pct": wilson_confidence_interval(d["passed"], d["total"]),
        }
        for k, d in agg_by_type.items()
    }
    diff_summary = {
        k: {
            "total_tasks": d["total"],
            "passed_tasks": d["passed"],
            "mean_accuracy_pct": round(statistics.mean(d["seed_accs"]), 2),
            "std_dev_pct": round(statistics.stdev(d["seed_accs"]), 2) if len(d["seed_accs"]) > 1 else None,
            "pooled_ci_95_pct": wilson_confidence_interval(d["passed"], d["total"]),
        }
        for k, d in agg_by_diff.items()
    }

    summary = {
        "evaluation_type": "OFFLINE_SIMULATED_MULTISEED_STATISTICAL_VALIDATION" if dry_run else "LIVE_MULTISEED_EVALUATION",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "model_evaluated": "offline-simulated-baseline" if dry_run else model_name,
        "seeds": target_seeds,
        "tasks_per_seed": easy_per_seed + medium_per_seed + hard_per_seed,
        "total_tasks_generated": agg_generated,
        "total_tasks_evaluated": agg_total,
        "total_tasks_quarantined": agg_quarantined,
        "total_passed": agg_passed,
        "mean_accuracy_pct": mean_acc,
        "std_dev_across_seeds_pct": std_acc,
        "pooled_ci_95_pct": wilson_confidence_interval(agg_passed, agg_total),
        "by_task_type": type_summary,
        "by_difficulty": diff_summary,
        "per_seed_runs": per_seed_summaries,
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def compare_models(
    manifest_path: str = "live_multi_model/manifest.json",
    models: list[str] | None = None,
    comparison_path: str = "submission_artifacts/live_cross_family_comparison.json",
    dry_run: bool = False,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    auto_generate_count: int = 105,
    verify_registry: bool = True,
) -> dict:
    m_path = Path(manifest_path)
    if not m_path.exists():
        m_path.parent.mkdir(parents=True, exist_ok=True)
        e_cnt = max(1, auto_generate_count // 3)
        m_cnt = max(1, auto_generate_count // 3)
        h_cnt = max(1, auto_generate_count - e_cnt - m_cnt)
        generate_stratified_dataset(
            easy_count=e_cnt, medium_count=m_cnt, hard_count=h_cnt, output_dir=str(m_path.parent), seed=77
        )
        validate_dataset(manifest_path=str(m_path), report_path=str(m_path.parent / "validation_report.json"))

    target_models = models or [
        "gemini-3.5-flash-lite",
        "cloudflare/@cf/meta/llama-3.2-11b-vision-instruct",
    ]
    leaderboard = []

    for m in target_models:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", m)
        per_model_report = Path(comparison_path).parent / f"eval_{safe_name}.json"
        rep = evaluate_dataset(
            manifest_path=str(m_path),
            report_path=str(per_model_report),
            model_name=m,
            provider="auto",
            dry_run=dry_run,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            verify_registry=verify_registry,
        )
        rel = rep["reliability_summary"]
        is_usable = rep["model_identity_status"] in ("VERIFIED", "ENDPOINT_IDENTIFIED", "OFFLINE_SIMULATION")
        leaderboard.append({
            "run_id": rep["reproducibility_metadata"]["run_id"],
            "manifest_sha256": rep["reproducibility_metadata"]["manifest_sha256"],
            "provider": rep["provider"],
            "model_requested": rep["model_requested"],
            "models_returned_by_api": rep["models_returned_by_api"],
            "model_identity_status": rep["model_identity_status"],
            "model_identity_mismatches": rep["model_identity_mismatches"],
            "strict_json_compliance_pct": rep["strict_json_compliance_pct"],
            "sample_tier": rep["sample_tier"],
            "pipeline_funnel": rep.get("pipeline_funnel"),
            "verified_model_accuracy_pct": rel["verified_model_accuracy_pct"] if is_usable else None,
            "verified_model_ci_95_pct": rel["verified_model_ci_95_pct"] if is_usable else None,
            "format_compliant_accuracy_pct": rel.get("format_compliant_accuracy_pct") if is_usable else None,
            "answered_only_accuracy_pct": rel["answered_only_accuracy_pct"] if is_usable else None,
            "answered_only_ci_95_pct": rel["answered_only_ci_95_pct"] if is_usable else None,
            "end_to_end_accuracy_pct": rel["end_to_end_accuracy_pct"] if is_usable else None,
            "end_to_end_ci_95_pct": rel["end_to_end_ci_95_pct"] if is_usable else None,
            "passed": f"{rel['model_correct']}/{rep['total_tasks']}",
            "model_visual_mistakes": rel["model_visual_mistakes"],
            "format_compliance_failures": rel["format_compliance_failures"],
            "api_or_identity_failures": rel["api_or_identity_failures"],
            "quarantined_count": rep["quarantined_count"],
            "avg_latency_ms": rep["avg_latency_ms"],
            "total_tokens": rep["total_token_usage"],
            "accuracy_by_task_type": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_task_type"].items()} if is_usable else None,
            "accuracy_by_difficulty": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_difficulty"].items()} if is_usable else None,
            "accuracy_by_returned_model": rep.get("accuracy_by_returned_model"),
        })

    summary = {
        "evaluation_type": "OFFLINE_SIMULATED_COMPARISON" if dry_run else "LIVE_CROSS_PROVIDER_FRONTIER_COMPARISON",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest_used": str(m_path),
        "manifest_sha256": _compute_file_sha256(str(m_path)),
        "models_compared": leaderboard,
    }
    Path(comparison_path).parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def benchmark_models_repeated(
    models: list[str] | None = None,
    easy_count: int = 35,
    medium_count: int = 35,
    hard_count: int = 35,
    runs: int = 3,
    output_dir: str = "live_scale_105",
    report_path: str = "submission_artifacts/live_multimodel_scale_report.json",
    dry_run: bool = False,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    same_manifest_across_runs: bool = True,
    request_delay_sec: float | None = None,
    reuse_existing_runs: bool = True,
) -> dict:
    target_models = models or [
        "gemini-3.5-flash-lite",
        "cloudflare/@cf/meta/llama-3.2-11b-vision-instruct",
    ]
    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    shared_dir = base_dir / "run_1_seed_42"
    shared_manifest = shared_dir / "manifest.json"
    if same_manifest_across_runs and not shared_manifest.exists():
        generate_stratified_dataset(
            easy_count=easy_count, medium_count=medium_count, hard_count=hard_count, output_dir=str(shared_dir), seed=42
        )

    model_summaries = []
    for m in target_models:
        safe_m = re.sub(r"[^a-zA-Z0-9_-]", "_", m)
        run_records = []
        agg_returned = {}

        for r_idx in range(1, runs + 1):
            seed_val = 42 if same_manifest_across_runs else (42 + (r_idx - 1) * 100)
            run_dir = shared_dir if same_manifest_across_runs else (base_dir / f"run_{r_idx}_seed_{seed_val}")
            manifest_file = run_dir / "manifest.json"
            if not manifest_file.exists():
                generate_stratified_dataset(
                    easy_count=easy_count, medium_count=medium_count, hard_count=hard_count, output_dir=str(run_dir), seed=seed_val
                )
            rep_file = run_dir / f"eval_{safe_m}_run{r_idx}.json"
            if reuse_existing_runs and rep_file.exists():
                rep = json.loads(rep_file.read_text(encoding="utf-8"))
            else:
                rep = evaluate_dataset(
                    manifest_path=str(manifest_file),
                    report_path=str(rep_file),
                    model_name=m,
                    provider="auto",
                    dry_run=dry_run,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                    request_delay_sec=request_delay_sec,
                )

            rel = rep["reliability_summary"]
            id_status = rep.get("model_identity_status", "VERIFIED")
            if m.strip().lower().startswith("cloudflare/") or m.strip().lower().startswith("@cf/"):
                id_status = "ENDPOINT_IDENTIFIED"

            for r in rep.get("detailed_results", []):
                rm = r.get("model_returned", "UNKNOWN")
                if r.get("outcome_group") != "api_failure":
                    agg_returned.setdefault(rm, {"total": 0, "passed": 0, "visual_mistakes": 0, "format_errors": 0})
                    agg_returned[rm]["total"] += 1
                    if r.get("outcome_group") == "model_correct":
                        agg_returned[rm]["passed"] += 1
                    elif r.get("outcome_group") == "model_mistake":
                        agg_returned[rm]["visual_mistakes"] += 1
                    elif r.get("outcome_group") == "format_failure":
                        agg_returned[rm]["format_errors"] += 1

            gen_cnt = rep.get("total_tasks_generated", rep["total_tasks"] + rep.get("quarantined_count", 0))
            run_records.append({
                "run": r_idx,
                "seed": seed_val,
                "run_id": rep["reproducibility_metadata"]["run_id"],
                "manifest_sha256": rep["reproducibility_metadata"]["manifest_sha256"],
                "models_returned": rep["models_returned_by_api"],
                "model_identity_status": id_status,
                "tasks_generated": gen_cnt,
                "tasks_validated": rep["total_tasks"],
                "tasks_quarantined": rep.get("quarantined_count", 0),
                "tasks_evaluated_by_model": rel["valid_model_responses"],
                "model_correct": rel["model_correct"],
                "model_visual_mistakes": rel["model_visual_mistakes"],
                "format_compliance_failures": rel["format_compliance_failures"],
                "api_or_identity_failures": rel["api_or_identity_failures"],
                "verified_model_accuracy_pct": rel["verified_model_accuracy_pct"],
                "end_to_end_accuracy_pct": rel["end_to_end_accuracy_pct"],
                "end_to_end_ci_95_pct": rel["end_to_end_ci_95_pct"],
                "avg_latency_ms": rep["avg_latency_ms"],
                "accuracy_by_task_type": rep["accuracy_by_task_type"],
                "accuracy_by_difficulty": rep["accuracy_by_difficulty"],
            })

        for rm_stats in agg_returned.values():
            rm_stats["end_to_end_accuracy_pct"] = round((rm_stats["passed"] / rm_stats["total"]) * 100, 2) if rm_stats["total"] else 0.0
            fc = rm_stats["passed"] + rm_stats["visual_mistakes"]
            rm_stats["format_compliant_accuracy_pct"] = round((rm_stats["passed"] / fc) * 100, 2) if fc else None

        model_accs = [x["verified_model_accuracy_pct"] for x in run_records if x["verified_model_accuracy_pct"] is not None]
        e2e_accs = [x["end_to_end_accuracy_pct"] for x in run_records]
        tot_generated = sum(x["tasks_generated"] for x in run_records)
        tot_validated = sum(x["tasks_validated"] for x in run_records)
        tot_quarantined = sum(x["tasks_quarantined"] for x in run_records)
        tot_evaluated = sum(x["tasks_evaluated_by_model"] for x in run_records)
        tot_correct = sum(x["model_correct"] for x in run_records)
        tot_visual_err = sum(x["model_visual_mistakes"] for x in run_records)
        tot_fmt_err = sum(x["format_compliance_failures"] for x in run_records)
        tot_api_err = sum(x["api_or_identity_failures"] for x in run_records)
        fc_total = tot_correct + tot_visual_err

        model_summaries.append({
            "model_requested": m,
            "model_identity_status": run_records[-1]["model_identity_status"],
            "runs_completed": runs,
            "tasks_per_run": easy_count + medium_count + hard_count,
            "pipeline_funnel": {
                "1_tasks_generated": tot_generated,
                "2_tasks_validated": tot_validated,
                "2b_tasks_quarantined_invalid": tot_quarantined,
                "3_tasks_evaluated_by_model": tot_evaluated,
                "3b_api_or_identity_failures": tot_api_err,
                "4a_model_correct": tot_correct,
                "4b_model_incorrect_visual_mistake": tot_visual_err,
                "4c_model_incorrect_format_failure": tot_fmt_err,
            },
            "mean_model_accuracy_pct": round(statistics.mean(model_accs), 2) if model_accs else None,
            "std_dev_model_accuracy_pct": round(statistics.stdev(model_accs), 2) if len(model_accs) > 1 else None,
            "pooled_model_accuracy_ci_95_pct": wilson_confidence_interval(tot_correct, tot_evaluated) if tot_evaluated else None,
            "mean_end_to_end_accuracy_pct": round(statistics.mean(e2e_accs), 2),
            "std_dev_across_runs_pct": round(statistics.stdev(e2e_accs), 2) if len(e2e_accs) > 1 else None,
            "pooled_end_to_end_ci_95_pct": wilson_confidence_interval(tot_correct, tot_validated),
            "pooled_verified_model_accuracy_pct": round((tot_correct / tot_evaluated) * 100, 2) if tot_evaluated else None,
            "pooled_format_compliant_accuracy_pct": round((tot_correct / fc_total) * 100, 2) if fc_total else None,
            "total_visual_mistakes": tot_visual_err,
            "total_format_errors": tot_fmt_err,
            "total_api_or_identity_errors": tot_api_err,
            "mean_latency_ms": round(statistics.mean(x["avg_latency_ms"] for x in run_records), 1),
            "by_returned_model": agg_returned,
            "per_run_results": run_records,
        })

    out = {
        "evaluation_type": "OFFLINE_SIMULATED_REPEATED_SCALE_BENCHMARK" if dry_run else "LIVE_REPEATED_SCALE_BENCHMARK",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "models_benchmarked": model_summaries,
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def generate_comparison_dashboard_md(
    report_path: str = "submission_artifacts/live_multimodel_scale_report.json",
    output_md: str = "submission_artifacts/comparison_dashboard.md",
) -> str:
    """Generates a Markdown dashboard explicitly separating generation, validation, model evaluation, and both SD metrics."""
    data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    lines = [
        "# Live Multimodal Benchmark Comparison Dashboard",
        "",
        f"- **Evaluation Type:** `{data.get('evaluation_type')}`",
        f"- **UTC Timestamp:** `{data.get('utc_timestamp')}`",
        "",
        "| Model | Identity Status | Runs | Generated | Validated | Evaluated | Correct | Visual Mistakes | Format Errors | API/ID Errors | Model Acc (Correct/Evaluated) | Pooled Model-Accuracy SD | Across-Run SD | 95% Wilson CI | Avg Latency (ms) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in data.get("models_benchmarked", []):
        funnel = m.get("pipeline_funnel", {})
        gen = funnel.get("1_tasks_generated", m.get("total_tasks_across_runs", 0))
        val = funnel.get("2_tasks_validated", m.get("total_tasks_across_runs", 0))
        evl = funnel.get("3_tasks_evaluated_by_model", val - m.get("total_api_or_identity_errors", 0))
        cor = funnel.get("4a_model_correct", 0)
        vis = funnel.get("4b_model_incorrect_visual_mistake", m.get("total_visual_mistakes", 0))
        fmt = funnel.get("4c_model_incorrect_format_failure", m.get("total_format_errors", 0))
        api = funnel.get("3b_api_or_identity_failures", m.get("total_api_or_identity_errors", 0))

        acc = m.get("mean_model_accuracy_pct")
        acc_str = f"{acc}%" if acc is not None else "N/A"

        model_sd = m.get("std_dev_model_accuracy_pct")
        model_sd_str = f"±{model_sd}%" if model_sd is not None else "N/A (1 run)"

        run_sd = m.get("std_dev_across_runs_pct")
        run_sd_str = f"±{run_sd}%" if run_sd is not None else "N/A (1 run)"

        ci = m.get("pooled_model_accuracy_ci_95_pct") or [0.0, 0.0]
        lines.append(
            f"| `{m['model_requested']}` | `{m.get('model_identity_status', 'UNKNOWN')}` | {m['runs_completed']} | "
            f"{gen} | {val} | {evl} | {cor} | {vis} | {fmt} | {api} | {acc_str} | {model_sd_str} | {run_sd_str} | [{ci[0]}%, {ci[1]}%] | {m['mean_latency_ms']} |"
        )

    content = "\n".join(lines) + "\n"
    Path(output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(output_md).write_text(content, encoding="utf-8")
    return content