import base64
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from PIL import Image
from google import genai


def normalize_answer(text: str, answer_type: str) -> str:
    """Extracts and normalizes an unambiguous core answer; rejects conflicting integers."""
    if not text:
        return ""
    cleaned = text.strip()

    if answer_type == "integer":
        # Strip commas inside numbers (e.g., 1,250 -> 1250) before scanning
        no_commas = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
        matches = re.findall(r"-?\d+", no_commas)
        unique_nums = set(matches)
        # Reject ambiguous responses containing conflicting numbers (e.g., "5 objects, final answer 7")
        if len(unique_nums) != 1:
            return ""
        return matches[0]

    cleaned = re.sub(r"[^\w\s-]", "", cleaned).strip().lower()
    return cleaned


def grade_response(predicted_raw: str, ground_truth: str, answer_type: str) -> tuple[bool, str]:
    """Compares normalized AI prediction against verified ground truth."""
    pred_norm = normalize_answer(predicted_raw, answer_type)
    gt_norm = normalize_answer(ground_truth, answer_type)
    if not pred_norm:
        return False, ""
    return pred_norm == gt_norm, pred_norm


def classify_failure(
    task_type: str, predicted_raw: str, predicted_norm: str, error_msg: str | None = None
) -> str:
    """Assigns an objective, evidence-based failure category without unverified guessing."""
    if error_msg:
        return f"API / Runtime Error: {error_msg[:60]}"
    if not predicted_raw or not predicted_raw.strip():
        return "Empty Response"
    if not predicted_norm:
        return "Unparseable / Conflicting Response"
    if task_type == "bar_chart":
        return "Incorrect Category / Rank Selection"
    if task_type == "shape_counting":
        return "Incorrect Object Count"
    if task_type == "table_lookup":
        return "Incorrect Cell Value Lookup"
    return "Unknown Visual Reasoning Error"


def detect_provider(model_name: str, provider: str | None = None) -> str:
    """Infers model family ('gemini', 'openai', or 'anthropic') from model ID if not explicitly passed."""
    if provider and provider != "auto":
        return provider.lower()
    m = model_name.lower()
    if m.startswith("claude") or "anthropic" in m:
        return "anthropic"
    if m.startswith("gpt") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4") or "/" in m:
        return "openai"
    return "gemini"


def _encode_image_b64(image_path: str) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


def query_gemini(image_path: str, question: str, model_name: str = "gemini-3.5-flash-lite") -> dict:
    """Adapter 1: Google Gemini multimodal vision API (strictly evaluates requested model_name, no silent substitution)."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)
    img = Image.open(image_path)
    last_err = None

    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(model=model_name, contents=[img, question])
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            usage = getattr(resp, "usage_metadata", None)
            tokens = {
                "input_tokens": getattr(usage, "prompt_token_count", None),
                "output_tokens": getattr(usage, "candidates_token_count", None),
            }
            return {
                "provider": "google-gemini",
                "model_id": model_name,
                "text": resp.text.strip() if resp.text else "",
                "latency_ms": latency_ms,
                "token_usage": tokens,
                "error": None,
            }
        except Exception as e:
            last_err = e
            err_s = str(e)
            if "503" in err_s or "UNAVAILABLE" in err_s or "429" in err_s:
                time.sleep(2 * (attempt + 1))
            else:
                raise
    raise last_err


def query_openai(image_path: str, question: str, model_name: str = "gpt-6.1-terra") -> dict:
    """Adapter 2: OpenAI Vision API (also supports OpenAI-compatible endpoints via OPENAI_BASE_URL)."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    b64 = _encode_image_b64(image_path)
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 64,
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=45) as r:
        data = json.loads(r.read().decode("utf-8"))
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    return {
        "provider": "openai",
        "model_id": data.get("model", model_name),
        "text": text,
        "latency_ms": latency_ms,
        "token_usage": {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        },
        "error": None,
    }


def query_anthropic(image_path: str, question: str, model_name: str = "claude-sonnet-5-5") -> dict:
    """Adapter 3: Anthropic Claude Vision Messages API."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

    b64 = _encode_image_b64(image_path)
    payload = {
        "model": model_name,
        "max_tokens": 64,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": question},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=45) as r:
        data = json.loads(r.read().decode("utf-8"))
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    text = "".join(blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text").strip()
    usage = data.get("usage", {})
    return {
        "provider": "anthropic",
        "model_id": data.get("model", model_name),
        "text": text,
        "latency_ms": latency_ms,
        "token_usage": {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        },
        "error": None,
    }


def query_multimodal_model(image_path: str, question: str, model_name: str, provider: str = "auto") -> dict:
    """Unified provider interface sending identical image + question to Gemini, OpenAI, or Anthropic."""
    resolved = detect_provider(model_name, provider)
    if resolved == "openai":
        return query_openai(image_path, question, model_name=model_name)
    if resolved == "anthropic":
        return query_anthropic(image_path, question, model_name=model_name)
    return query_gemini(image_path, question, model_name=model_name)


def simulate_model_response(task: dict, model_name: str = "simulated-vision-baseline") -> dict:
    """Offline deterministic baseline simulator (supports distinct simulated model profiles)."""
    rng = random.Random(f"{task['task_id']}:{model_name}")
    acc_prob = {"easy": 0.95, "medium": 0.80, "hard": 0.65}[task["difficulty"]]
    latency_ms = round(rng.uniform(320.0, 980.0), 1)
    tokens = {"input_tokens": rng.randint(420, 680), "output_tokens": rng.randint(2, 8)}

    if rng.random() < acc_prob:
        text = task["ground_truth"]
    elif task["answer_type"] == "integer":
        gt_int = int(task["ground_truth"])
        text = str(max(0, gt_int + rng.choice([-2, -1, 1, 2])))
    else:
        labels = task.get("metadata", {}).get("labels", ["Alpha", "Beta"])
        wrong_choices = [lbl for lbl in labels if lbl != task["ground_truth"]]
        text = rng.choice(wrong_choices) if wrong_choices else "Unknown"

    return {
        "provider": "simulated",
        "model_id": model_name,
        "text": text,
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
) -> dict:
    """Evaluates a frontier multimodal model on identical tasks and records accuracy, latency & tokens."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    results = []
    by_type = {}
    failure_breakdown = {}
    latencies = []
    total_input_tokens = 0
    total_output_tokens = 0
    error_count = 0

    for task in tasks:
        t_type = task["task_type"]
        by_type.setdefault(t_type, {"total": 0, "passed": 0})
        by_type[t_type]["total"] += 1

        if dry_run:
            call_res = simulate_model_response(task, model_name=model_name)
        else:
            try:
                call_res = query_multimodal_model(
                    task["image_path"], task["question"], model_name=model_name, provider=provider
                )
            except RuntimeError:
                raise
            except Exception as exc:
                error_count += 1
                call_res = {
                    "provider": detect_provider(model_name, provider),
                    "model_id": model_name,
                    "text": "",
                    "latency_ms": 0.0,
                    "token_usage": {"input_tokens": None, "output_tokens": None},
                    "error": str(exc),
                }
            time.sleep(0.8)

        latencies.append(call_res["latency_ms"])
        in_tok = call_res["token_usage"].get("input_tokens") or 0
        out_tok = call_res["token_usage"].get("output_tokens") or 0
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        passed, norm_pred = grade_response(call_res["text"], task["ground_truth"], task["answer_type"])
        failure_reason = None
        if passed:
            by_type[t_type]["passed"] += 1
        else:
            failure_reason = classify_failure(t_type, call_res["text"], norm_pred, call_res["error"])
            failure_breakdown[failure_reason] = failure_breakdown.get(failure_reason, 0) + 1

        results.append({
            "task_id": task["task_id"],
            "task_type": t_type,
            "difficulty": task["difficulty"],
            "provider": call_res["provider"],
            "model_id": call_res["model_id"],
            "question": task["question"],
            "ground_truth": task["ground_truth"],
            "model_raw_output": call_res["text"],
            "model_normalized": norm_pred,
            "latency_ms": call_res["latency_ms"],
            "token_usage": call_res["token_usage"],
            "error": call_res["error"],
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "failure_category": failure_reason,
        })

    total = len(tasks)
    passed_count = sum(1 for r in results if r["passed"])
    accuracy = round((passed_count / total) * 100, 2) if total else 0.0
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    for t_type, stats in by_type.items():
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2)

    report = {
        "provider": detect_provider(model_name, provider) if not dry_run else "simulated",
        "model_evaluated": model_name,
        "total_tasks": total,
        "passed_tasks": passed_count,
        "failed_tasks": total - passed_count,
        "api_errors": error_count,
        "overall_accuracy_pct": accuracy,
        "avg_latency_ms": avg_latency,
        "total_token_usage": {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens},
        "accuracy_by_task_type": by_type,
        "failure_mode_analysis": failure_breakdown,
        "detailed_results": results,
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def compare_models(
    manifest_path: str = "generated_tasks/manifest.json",
    models: list[str] | None = None,
    comparison_path: str = "generated_tasks/model_comparison.json",
    dry_run: bool = False,
) -> dict:
    """Runs identical images and questions across multiple frontier model families and saves a benchmark matrix."""
    target_models = models or ["gemini-3.5-flash-lite", "gpt-6.1-terra", "claude-sonnet-5-5"]
    leaderboard = []

    for m in target_models:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", m)
        per_model_report = Path(comparison_path).parent / f"eval_{safe_name}.json"
        rep = evaluate_dataset(
            manifest_path=manifest_path,
            report_path=str(per_model_report),
            model_name=m,
            dry_run=dry_run,
        )
        leaderboard.append({
            "provider": rep["provider"],
            "model_id": rep["model_evaluated"],
            "overall_accuracy_pct": rep["overall_accuracy_pct"],
            "passed": f"{rep['passed_tasks']}/{rep['total_tasks']}",
            "avg_latency_ms": rep["avg_latency_ms"],
            "total_tokens": rep["total_token_usage"],
            "api_errors": rep["api_errors"],
            "accuracy_by_task_type": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_task_type"].items()},
        })

    summary = {"manifest_used": manifest_path, "models_compared": leaderboard}
    Path(comparison_path).parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary