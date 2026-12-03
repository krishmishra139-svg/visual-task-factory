import base64
import json
import math
import os
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path
from PIL import Image
from google import genai
from generator import generate_dataset, generate_stratified_dataset
from validator import validate_single_task


SUPPORTED_PROVIDERS = {"auto", "gemini", "openrouter", "groq"}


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


def normalize_answer(text: str, answer_type: str) -> str:
    """Extracts and normalizes an unambiguous core answer; rejects conflicting numeric answers."""
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and "answer" in parsed:
                cleaned = str(parsed["answer"]).strip()
        except json.JSONDecodeError:
            pass

    if answer_type == "integer":
        no_commas = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
        matches = re.findall(r"-?\d+", no_commas)
        if len(set(matches)) != 1:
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


def classify_failure(predicted_raw: str, predicted_norm: str, error_msg: str | None = None) -> str:
    """Assigns strictly objective, evidence-based failure labels."""
    if error_msg:
        return "API error"
    if not predicted_raw or not predicted_raw.strip():
        return "Empty answer"
    if not predicted_norm:
        return "Invalid answer format"
    return "Incorrect answer"


def detect_provider(model_name: str, provider: str | None = None) -> str:
    """
    Strictly resolves provider selection across ('auto', 'gemini', 'openrouter', 'groq').
    Explicit provider values ('gemini', 'openrouter', 'groq') are NEVER silently overridden.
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
    """Strips optional 'groq/' routing prefix when sending model ID to Groq's API."""
    if provider == "groq" and model_name.lower().startswith("groq/"):
        return model_name.split("/", 1)[1]
    return model_name


def _encode_image_b64(image_path: str) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


def query_gemini(image_path: str, question: str, model_name: str = "gemini-3.5-flash-lite") -> dict:
    """Adapter 1: Google Gemini Vision API."""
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
                "provider": "gemini",
                "model_requested": model_name,
                "model_id": getattr(resp, "model_version", None) or model_name,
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


def query_openrouter(image_path: str, question: str, model_name: str = "openrouter/free") -> dict:
    """Adapter 2: Genuine OpenRouter Multimodal Chat Completions API (https://openrouter.ai/api/v1/chat/completions)."""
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
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/krishmishra139-svg/visual-task-factory",
            "X-Title": "Visual Task Factory Benchmark",
        },
        method="POST",
    )

    last_err = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                data = json.loads(r.read().decode("utf-8"))
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            return {
                "provider": "openrouter",
                "model_requested": model_name,
                "model_id": data.get("model", model_name),
                "text": text,
                "latency_ms": latency_ms,
                "token_usage": {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                },
                "error": None,
            }
        except Exception as e:
            last_err = e
            if "429" in str(e) or "503" in str(e):
                time.sleep(3 * (attempt + 1))
            else:
                raise
    raise last_err


def query_groq(image_path: str, question: str, model_name: str = "qwen/qwen3.8-27b") -> dict:
    """Adapter 3: Genuine Groq Cloud Multimodal API (https://api.groq.com/openai/v1/chat/completions)."""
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
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0,
    }
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "VisualTaskFactory/1.0",
        },
        method="POST",
    )

    last_err = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                data = json.loads(r.read().decode("utf-8"))
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {})
            return {
                "provider": "groq",
                "model_requested": model_name,
                "model_id": data.get("model", api_model),
                "text": text,
                "latency_ms": latency_ms,
                "token_usage": {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                },
                "error": None,
            }
        except Exception as e:
            last_err = e
            if "429" in str(e) or "503" in str(e):
                time.sleep(4 * (attempt + 1))
            else:
                raise
    raise last_err


def query_multimodal_model(image_path: str, question: str, model_name: str, provider: str = "auto") -> dict:
    """
    Unified dispatcher routing identically formatted image + question payloads to:
      - 'gemini'     -> query_gemini
      - 'openrouter' -> query_openrouter
      - 'groq'       -> query_groq
    """
    resolved = detect_provider(model_name, provider)
    if resolved == "gemini":
        return query_gemini(image_path, question, model_name=model_name)
    if resolved == "openrouter":
        return query_openrouter(image_path, question, model_name=model_name)
    if resolved == "groq":
        return query_groq(image_path, question, model_name=model_name)
    raise ValueError(f"Unrecognized resolved provider: {resolved}")


def simulate_model_response(task: dict, model_name: str = "simulated-vision-baseline") -> dict:
    """Offline deterministic baseline simulator with difficulty & task-type sensitivity."""
    rng = random.Random(f"{task['task_id']}:{model_name}")
    base_prob = {"easy": 0.94, "medium": 0.81, "hard": 0.66}[task["difficulty"]]
    type_offset = {"bar_chart": 0.03, "shape_counting": -0.02, "table_lookup": -0.01}.get(task["task_type"], 0.0)
    acc_prob = max(0.05, min(0.99, base_prob + type_offset))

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
        "model_requested": model_name,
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
    """
    Independently validates every task via validate_single_task() prior to evaluation,
    quarantining invalid tasks with recorded rejection reasons, and evaluates valid tasks.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    resolved_provider = detect_provider(model_name, provider) if not dry_run else "simulated"
    results = []
    quarantined_invalid_tasks = []
    by_type = {}
    by_difficulty = {}
    failure_breakdown = {}
    latencies = []
    total_input_tokens = 0
    total_output_tokens = 0
    error_count = 0
    returned_models = set()

    for task in tasks:
        verdict = validate_single_task(task)
        if not verdict["valid"]:
            quarantined_invalid_tasks.append(verdict)
            continue

        t_type = task["task_type"]
        diff = task["difficulty"]
        by_type.setdefault(t_type, {"total": 0, "passed": 0})
        by_type[t_type]["total"] += 1
        by_difficulty.setdefault(diff, {"total": 0, "passed": 0})
        by_difficulty[diff]["total"] += 1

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
                    "provider": resolved_provider,
                    "model_requested": model_name,
                    "model_id": model_name,
                    "text": "",
                    "latency_ms": 0.0,
                    "token_usage": {"input_tokens": None, "output_tokens": None},
                    "error": str(exc),
                }
            time.sleep(3.0 if resolved_provider in ("openrouter", "groq") else 0.5)

        returned_models.add(call_res["model_id"])
        latencies.append(call_res["latency_ms"])
        in_tok = call_res["token_usage"].get("input_tokens") or 0
        out_tok = call_res["token_usage"].get("output_tokens") or 0
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        passed, norm_pred = grade_response(call_res["text"], task["ground_truth"], task["answer_type"])
        failure_reason = None
        if passed:
            by_type[t_type]["passed"] += 1
            by_difficulty[diff]["passed"] += 1
        else:
            failure_reason = classify_failure(call_res["text"], norm_pred, call_res["error"])
            failure_breakdown[failure_reason] = failure_breakdown.get(failure_reason, 0) + 1

        results.append({
            "task_id": task["task_id"],
            "task_type": t_type,
            "difficulty": diff,
            "provider_requested": provider,
            "provider": call_res["provider"],
            "model_requested": call_res.get("model_requested", model_name),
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

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    accuracy = round((passed_count / total) * 100, 2) if total else 0.0
    overall_ci = wilson_confidence_interval(passed_count, total)
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    for stats in by_type.values():
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2)
        stats["ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["total"])
    for stats in by_difficulty.values():
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2)
        stats["ci_95_pct"] = wilson_confidence_interval(stats["passed"], stats["total"])

    report = {
        "provider_requested": provider,
        "provider": resolved_provider,
        "model_evaluated": model_name,
        "models_returned_by_api": sorted(returned_models),
        "sample_tier": "large_scale_benchmark" if total >= 100 else "bounded_smoke_benchmark",
        "total_tasks": total,
        "quarantined_count": len(quarantined_invalid_tasks),
        "quarantined_invalid_tasks": quarantined_invalid_tasks,
        "passed_tasks": passed_count,
        "failed_tasks": total - passed_count,
        "api_errors": error_count,
        "overall_accuracy_pct": accuracy,
        "overall_ci_95_pct": overall_ci,
        "avg_latency_ms": avg_latency,
        "total_token_usage": {"input_tokens": total_input_tokens, "output_tokens": total_output_tokens},
        "accuracy_by_task_type": by_type,
        "accuracy_by_difficulty": by_difficulty,
        "failure_mode_analysis": failure_breakdown,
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
        )
        leaderboard.append({
            "provider": rep["provider"],
            "model_requested": rep["model_evaluated"],
            "models_returned_by_api": rep["models_returned_by_api"],
            "sample_tier": rep["sample_tier"],
            "overall_accuracy_pct": rep["overall_accuracy_pct"],
            "overall_ci_95_pct": rep["overall_ci_95_pct"],
            "passed": f"{rep['passed_tasks']}/{rep['total_tasks']}",
            "quarantined_count": rep["quarantined_count"],
            "avg_latency_ms": rep["avg_latency_ms"],
            "total_tokens": rep["total_token_usage"],
            "api_errors": rep["api_errors"],
            "accuracy_by_task_type": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_task_type"].items()},
            "accuracy_by_difficulty": {k: v["accuracy_pct"] for k, v in rep["accuracy_by_difficulty"].items()},
        })

    summary = {"manifest_used": manifest_path, "models_compared": leaderboard}
    Path(comparison_path).parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary