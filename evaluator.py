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
from validator import validate_single_task


SUPPORTED_PROVIDERS = {"auto", "gemini", "openrouter", "groq"}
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
        'Respond ONLY with a valid JSON object in the exact format {"answer": "<value>"} '
        "with no markdown fences, no commentary, and no extra keys."
    )


def parse_strict_json_answer(raw_text: str) -> tuple[str, bool, str | None]:
    """
    Strictly parses a JSON response of shape {"answer": <scalar>}.
    Returns: (extracted_value, used_strict_json, parse_warning_or_error)
    """
    if not raw_text or not raw_text.strip():
        return "", False, "Empty model output"

    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    # Unwrap ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate_json = fence_match.group(1).strip() if fence_match else cleaned

    # Attempt direct JSON object parse or extract first balanced {...} object
    json_obj = None
    if candidate_json.startswith("{") and candidate_json.endswith("}"):
        try:
            json_obj = json.loads(candidate_json)
        except json.JSONDecodeError:
            json_obj = None
    else:
        brace_match = re.search(r"\{[^{}]*\"answer\"[^{}]*\}", candidate_json, flags=re.DOTALL)
        if brace_match:
            try:
                json_obj = json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                json_obj = None

    if isinstance(json_obj, dict):
        if "answer" not in json_obj:
            return "", False, "JSON object missing required 'answer' key"
        val = json_obj["answer"]
        if isinstance(val, (dict, list)) or val is None:
            return "", False, "JSON 'answer' must be a scalar string or integer"
        return str(val).strip(), True, None

    # Fallback: plain scalar text (when a model ignores JSON instruction)
    return cleaned, False, "Non-JSON plain text fallback"


def normalize_answer(text: str, answer_type: str) -> tuple[str, bool, str | None]:
    """
    Parses strict JSON first, then normalizes the scalar answer by type.
    Returns: (normalized_answer, parsed_strict_json, format_issue)
    """
    extracted, used_json, parse_note = parse_strict_json_answer(text)
    if not extracted:
        return "", used_json, parse_note

    if answer_type == "integer":
        no_commas = re.sub(r"(?<=\d),(?=\d)", "", extracted)
        matches = re.findall(r"-?\d+", no_commas)
        if len(set(matches)) != 1:
            return "", used_json, f"Ambiguous or missing integer in '{extracted}'"
        return matches[0], used_json, None

    norm_str = re.sub(r"[^\w\s-]", "", extracted).strip().lower()
    if not norm_str:
        return "", used_json, "Empty string after normalization"
    return norm_str, used_json, None


def grade_response(predicted_raw: str, ground_truth: str, answer_type: str) -> tuple[bool, str, bool, str | None]:
    """
    Compares parsed & normalized AI prediction against verified ground truth.
    Returns: (passed, normalized_pred, parsed_strict_json, format_issue)
    """
    pred_norm, used_json, format_issue = normalize_answer(predicted_raw, answer_type)
    gt_norm, _, _ = normalize_answer(ground_truth, answer_type)
    if not pred_norm:
        return False, "", used_json, format_issue
    return pred_norm == gt_norm, pred_norm, used_json, None


def classify_outcome(
    passed: bool,
    predicted_raw: str,
    predicted_norm: str,
    error_info: dict | None = None,
) -> tuple[str, str | None]:
    """
    Separates infrastructure/API failures from genuine model evaluation outcomes:
      - outcome_group: 'api_failure' | 'model_correct' | 'model_mistake'
      - failure_reason: specific subcategory when not passed
    """
    if error_info:
        return "api_failure", error_info.get("category", "API error")
    if passed:
        return "model_correct", None
    if not predicted_raw or not predicted_raw.strip():
        return "model_mistake", "Empty model response"
    if not predicted_norm:
        return "model_mistake", "Invalid / unparseable answer format"
    return "model_mistake", "Wrong answer value"


def detect_provider(model_name: str, provider: str | None = None) -> str:
    """
    Strictly resolves provider selection across ('auto', 'gemini', 'openrouter', 'groq').
    Explicit provider selections ('gemini', 'openrouter', 'groq') are NEVER silently overridden.
    """
    if provider is not None:
        normalized_p = provider.strip().lower()
        if normalized_p not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported provider '{provider}'. Expected one of {sorted(SUPPORTED_PROVIDERS)}.")
        if normalized_p != "auto":
            return normalized_p

    m = model_name.strip().lower()
    if m.startswith("groq/"):
        return "groq"
    if m.endswith(":free") or m.startswith("openrouter/"):
        return "openrouter"
    if "/" in m:
        return "openrouter"
    return "gemini"


def _strip_provider_prefix(model_name: str, provider: str) -> str:
    if provider == "groq" and model_name.lower().startswith("groq/"):
        return model_name.split("/", 1)[1]
    return model_name


def verify_model_identity(requested_model: str, returned_model: str | None) -> tuple[str, bool]:
    """
    Verifies whether the API returned the requested model ID or silently substituted another model.
    Returns: (resolved_returned_model, is_exact_or_versioned_match)
    """
    req_clean = _strip_provider_prefix(requested_model.strip(), "groq").lower()
    if req_clean.endswith(":free"):
        req_clean = req_clean[:-5]
    ret_raw = (returned_model or "").strip()
    if not ret_raw:
        return "UNKNOWN", False
    ret_clean = ret_raw.lower()
    if ret_clean.endswith(":free"):
        ret_clean = ret_clean[:-5]

    # Match exact ID or dated/versioned snapshot suffix (e.g., gemini-3.5-flash-lite -> gemini-3.5-flash-lite-001)
    matched = (ret_clean == req_clean) or ret_clean.startswith(req_clean + "-") or req_clean.endswith("/" + ret_clean)
    return ret_raw, matched


def _is_transient_error(exc: Exception) -> tuple[bool, str, int | None]:
    """Classifies an exception into (is_retryable, error_category, http_status_code)."""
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
    """
    Executes an HTTP JSON POST with strict per-attempt timeout and exponential backoff + jitter
    for transient errors; fails immediately on permanent client/auth errors.
    Returns: (parsed_json_response, total_latency_ms, attempts_used)
    """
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
    """Adapter 1: Google Gemini Vision API with strict JSON mode, timeout, retry & model identity verification."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key, http_options={"timeout": int(timeout_sec * 1000)})
    prompt = build_strict_json_prompt(question)
    img = Image.open(image_path)
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=96,
                    response_mime_type="application/json",
                ),
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            usage = getattr(resp, "usage_metadata", None)
            returned_raw = getattr(resp, "model_version", None) or model_name
            returned_id, id_matched = verify_model_identity(model_name, returned_raw)
            return {
                "provider": "gemini",
                "model_requested": model_name,
                "model_returned": returned_id,
                "model_identity_verified": id_matched,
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


def query_openrouter(
    image_path: str,
    question: str,
    model_name: str = "openrouter/free",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Adapter 2: Genuine OpenRouter Multimodal API with strict JSON instruction, timeout, retry & identity check."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")

    b64 = _encode_image_b64(image_path)
    payload = {
        "model": model_name,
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
        "HTTP-Referer": "https://github.com/krishmishra139-svg/visual-task-factory",
        "X-Title": "Visual Task Factory Benchmark",
    }

    data, latency_ms, attempts = _post_json_with_retry(
        "https://openrouter.ai/api/v1/chat/completions",
        payload=payload,
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    returned_id, id_matched = verify_model_identity(model_name, data.get("model"))
    return {
        "provider": "openrouter",
        "model_requested": model_name,
        "model_returned": returned_id,
        "model_identity_verified": id_matched,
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
    model_name: str = "qwen/qwen3.8-27b",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Adapter 3: Genuine Groq Cloud Multimodal API with strict JSON instruction, timeout, retry & identity check."""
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
    """Unified provider dispatcher enforcing explicit routing, timeouts, retries, and identity checks."""
    resolved = detect_provider(model_name, provider)
    if resolved == "gemini":
        return query_gemini(image_path, question, model_name=model_name, timeout_sec=timeout_sec, max_retries=max_retries)
    if resolved == "openrouter":
        return query_openrouter(image_path, question, model_name=model_name, timeout_sec=timeout_sec, max_retries=max_retries)
    if resolved == "groq":
        return query_groq(image_path, question, model_name=model_name, timeout_sec=timeout_sec, max_retries=max_retries)
    raise ValueError(f"Unrecognized resolved provider: {resolved}")


def simulate_model_response(task: dict, model_name: str = "simulated-vision-baseline") -> dict:
    """Offline deterministic baseline simulator emitting strict JSON responses."""
    rng = random.Random(f"{task['task_id']}:{model_name}")
    base_prob = {"easy": 0.94, "medium": 0.81, "hard": 0.66}[task["difficulty"]]
    type_offset = {"bar_chart": 0.03, "shape_counting": -0.02, "table_lookup": -0.01}.get(task["task_type"], 0.0)
    acc_prob = max(0.05, min(0.99, base_prob + type_offset))

    latency_ms = round(rng.uniform(320.0, 980.0), 1)
    tokens = {"input_tokens": rng.randint(420, 680), "output_tokens": rng.randint(6, 12)}

    if rng.random() < acc_prob:
        ans = task["ground_truth"]
    elif task["answer_type"] == "integer":
        gt_int = int(task["ground_truth"])
        ans = str(max(0, gt_int + rng.choice([-2, -1, 1, 2])))
    else:
        labels = task.get("metadata", {}).get("labels", ["Alpha", "Beta"])
        wrong_choices = [lbl for lbl in labels if lbl != task["ground_truth"]]
        ans = rng.choice(wrong_choices) if wrong_choices else "Unknown"

    return {
        "provider": "simulated",
        "model_requested": model_name,
        "model_returned": model_name,
        "model_identity_verified": True,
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
) -> dict:
    """
    Reproducible, reliability-hardened evaluation loop:
      - Gates every task with independent visual validation (validate_single_task)
      - Enforces strict provider routing, timeout, retries & model identity verification
      - Parses strict JSON outputs
      - Separates API infrastructure failures from genuine model mistakes
      - Emits SHA-256 manifest fingerprint & reproducible execution metadata
    """
    manifest_sha256 = _compute_file_sha256(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    resolved_provider = detect_provider(model_name, provider) if not dry_run else "simulated"
    run_timestamp = datetime.now(timezone.utc).isoformat()
    run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{manifest_sha256[:8]}"

    results = []
    quarantined_invalid_tasks = []
    by_type = {}
    by_difficulty = {}
    api_failure_breakdown = {}
    model_mistake_breakdown = {}
    latencies = []
    total_input_tokens = 0
    total_output_tokens = 0
    api_error_count = 0
    model_mistake_count = 0
    strict_json_compliant_count = 0
    identity_mismatch_count = 0
    returned_models = set()

    for task in tasks:
        verdict = validate_single_task(task)
        if not verdict["valid"]:
            quarantined_invalid_tasks.append(verdict)
            continue

        t_type = task["task_type"]
        diff = task["difficulty"]
        by_type.setdefault(t_type, {"total": 0, "answered": 0, "api_errors": 0, "passed": 0})
        by_type[t_type]["total"] += 1
        by_difficulty.setdefault(diff, {"total": 0, "answered": 0, "api_errors": 0, "passed": 0})
        by_difficulty[diff]["total"] += 1

        if dry_run:
            call_res = simulate_model_response(task, model_name=model_name)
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
                    "model_returned": "NONE_API_ERROR",
                    "model_identity_verified": False,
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
            time.sleep(2.5 if resolved_provider in ("openrouter", "groq") else 0.4)

        err_obj = call_res.get("error")
        if isinstance(err_obj, str):
            err_obj = {"category": "API_ERROR", "http_status": None, "message": err_obj}

        if err_obj is None:
            returned_models.add(call_res["model_returned"])
            if not call_res.get("model_identity_verified", True):
                identity_mismatch_count += 1
            latencies.append(call_res["latency_ms"])
            by_type[t_type]["answered"] += 1
            by_difficulty[diff]["answered"] += 1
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

        outcome_group, failure_reason = classify_outcome(passed, call_res["text"], norm_pred, err_obj)

        if outcome_group == "model_correct":
            by_type[t_type]["passed"] += 1
            by_difficulty[diff]["passed"] += 1
        elif outcome_group == "api_failure":
            cat = failure_reason or "API_ERROR"
            api_failure_breakdown[cat] = api_failure_breakdown.get(cat, 0) + 1
        elif outcome_group == "model_mistake":
            model_mistake_count += 1
            cat = failure_reason or "Wrong answer value"
            model_mistake_breakdown[cat] = model_mistake_breakdown.get(cat, 0) + 1

        results.append({
            "task_id": task["task_id"],
            "task_type": t_type,
            "difficulty": diff,
            "provider_requested": provider,
            "provider": call_res["provider"],
            "model_requested": call_res.get("model_requested", model_name),
            "model_returned": call_res.get("model_returned", model_name),
            "model_identity_verified": call_res.get("model_identity_verified", True),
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

    # Separate accuracy on valid answered responses vs. end-to-end across all tasks
    answered_accuracy = round((passed_count / answered_count) * 100, 2) if answered_count else 0.0
    answered_ci = wilson_confidence_interval(passed_count, answered_count)
    end_to_end_accuracy = round((passed_count / total) * 100, 2) if total else 0.0
    end_to_end_ci = wilson_confidence_interval(passed_count, total)
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    for stats in by_type.values():
        stats["answered_accuracy_pct"] = round((stats["passed"] / stats["answered"]) * 100, 2) if stats["answered"] else 0.0
        stats["answered_ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["answered"])
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2) if stats["total"] else 0.0
        stats["ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["total"])

    for stats in by_difficulty.values():
        stats["answered_accuracy_pct"] = round((stats["passed"] / stats["answered"]) * 100, 2) if stats["answered"] else 0.0
        stats["answered_ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["answered"])
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2) if stats["total"] else 0.0
        stats["ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["total"])

    report = {
        "reproducibility_metadata": {
            "run_id": run_id,
            "utc_timestamp": run_timestamp,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha256,
            "mode": "dry_run" if dry_run else "live_api",
            "timeout_sec": timeout_sec,
            "max_retries": max_retries,
            "temperature": 0.0,
            "python_version": platform.python_version(),
        },
        "provider_requested": provider,
        "provider": resolved_provider,
        "model_requested": model_name,
        "models_returned_by_api": sorted(returned_models),
        "model_identity_mismatches": identity_mismatch_count,
        "strict_json_compliance_pct": round((strict_json_compliant_count / answered_count) * 100, 2) if answered_count else 0.0,
        "sample_tier": "large_scale_benchmark" if total >= 100 else "bounded_smoke_benchmark",
        "total_tasks": total,
        "quarantined_count": len(quarantined_invalid_tasks),
        "quarantined_invalid_tasks": quarantined_invalid_tasks,
        "reliability_summary": {
            "valid_model_responses": answered_count,
            "model_correct": passed_count,
            "model_mistakes": model_mistake_count,
            "api_failures": api_error_count,
            "answered_only_accuracy_pct": answered_accuracy,
            "answered_only_ci_95_pct": answered_ci,
            "end_to_end_accuracy_pct": end_to_end_accuracy,
            "end_to_end_ci_95_pct": end_to_end_ci,
        },
        "passed_tasks": passed_count,
        "failed_tasks": total - passed_count,
        "api_errors": api_error_count,
        "overall_accuracy_pct": end_to_end_accuracy,
        "overall_ci_95_pct": end_to_end_ci,
        "avg_latency_ms": avg_latency,
        "total_token_usage": {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens},
        "accuracy_by_task_type": by_type,
        "accuracy_by_difficulty": by_difficulty,
        "api_failure_analysis": api_failure_breakdown,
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
    model_name: str = "simulated-vision-baseline",
    dry_run: bool = True,
) -> dict:
    """Runs multi-seed statistical validation (default: 3 seeds x 200 tasks = 600 tasks) with mean, SD & 95% CIs."""
    target_seeds = seeds or [42, 101, 202]
    per_seed_summaries = []
    agg_passed = 0
    agg_total = 0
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
        per_seed_summaries.append({
            "seed": s,
            "run_id": rep["reproducibility_metadata"]["run_id"],
            "manifest_sha256": rep["reproducibility_metadata"]["manifest_sha256"],
            "total_tasks": rep["total_tasks"],
            "quarantined_count": rep["quarantined_count"],
            "passed_tasks": rep["passed_tasks"],
            "overall_accuracy_pct": rep["overall_accuracy_pct"],
            "overall_ci_95_pct": rep["overall_ci_95_pct"],
            "by_task_type": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_task_type"].items()},
            "by_difficulty": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_difficulty"].items()},
        })
        agg_passed += rep["passed_tasks"]
        agg_total += rep["total_tasks"]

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
    std_acc = round(statistics.stdev(seed_accs), 2) if len(seed_accs) > 1 else 0.0

    type_summary = {}
    for k, d in agg_by_type.items():
        type_summary[k] = {
            "total_tasks": d["total"],
            "passed_tasks": d["passed"],
            "mean_accuracy_pct": round(statistics.mean(d["seed_accs"]), 2),
            "std_dev_pct": round(statistics.stdev(d["seed_accs"]), 2) if len(d["seed_accs"]) > 1 else 0.0,
            "pooled_ci_95_pct": wilson_confidence_interval(d["passed"], d["total"]),
        }

    diff_summary = {}
    for k, d in agg_by_diff.items():
        diff_summary[k] = {
            "total_tasks": d["total"],
            "passed_tasks": d["passed"],
            "mean_accuracy_pct": round(statistics.mean(d["seed_accs"]), 2),
            "std_dev_pct": round(statistics.stdev(d["seed_accs"]), 2) if len(d["seed_accs"]) > 1 else 0.0,
            "pooled_ci_95_pct": wilson_confidence_interval(d["passed"], d["total"]),
        }

    summary = {
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "model_evaluated": model_name,
        "mode": "dry_run_statistical_baseline" if dry_run else "live_api",
        "seeds": target_seeds,
        "tasks_per_seed": easy_per_seed + medium_per_seed + hard_per_seed,
        "total_tasks_evaluated": agg_total,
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
    manifest_path: str = "generated_tasks/manifest.json",
    models: list[str] | None = None,
    comparison_path: str = "generated_tasks/model_comparison.json",
    dry_run: bool = False,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> dict:
    """Runs identical images and questions across Google Gemini, OpenRouter, and Groq models."""
    target_models = models or [
        "gemini-3.5-flash-lite",
        "openrouter/free",
        "groq/qwen/qwen3.8-27b",
    ]
    leaderboard = []

    for m in target_models:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", m)
        per_model_report = Path(comparison_path).parent / f"eval_{safe_name}.json"
        rep = evaluate_dataset(
            manifest_path=manifest_path,
            report_path=str(per_model_report),
            model_name=m,
            provider="auto",
            dry_run=dry_run,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        rel = rep["reliability_summary"]
        leaderboard.append({
            "run_id": rep["reproducibility_metadata"]["run_id"],
            "manifest_sha256": rep["reproducibility_metadata"]["manifest_sha256"],
            "provider": rep["provider"],
            "model_requested": rep["model_requested"],
            "models_returned_by_api": rep["models_returned_by_api"],
            "model_identity_mismatches": rep["model_identity_mismatches"],
            "strict_json_compliance_pct": rep["strict_json_compliance_pct"],
            "sample_tier": rep["sample_tier"],
            "answered_only_accuracy_pct": rel["answered_only_accuracy_pct"],
            "answered_only_ci_95_pct": rel["answered_only_ci_95_pct"],
            "end_to_end_accuracy_pct": rel["end_to_end_accuracy_pct"],
            "end_to_end_ci_95_pct": rel["end_to_end_ci_95_pct"],
            "passed": f"{rel['model_correct']}/{rep['total_tasks']}",
            "model_mistakes": rel["model_mistakes"],
            "api_failures": rel["api_failures"],
            "quarantined_count": rep["quarantined_count"],
            "avg_latency_ms": rep["avg_latency_ms"],
            "total_tokens": rep["total_token_usage"],
            "accuracy_by_task_type": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_task_type"].items()},
            "accuracy_by_difficulty": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_difficulty"].items()},
        })

    summary = {
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest_used": manifest_path,
        "manifest_sha256": _compute_file_sha256(manifest_path),
        "models_compared": leaderboard,
    }
    Path(comparison_path).parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary