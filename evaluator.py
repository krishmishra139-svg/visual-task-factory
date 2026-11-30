import json
import os
import random
import re
import time
from pathlib import Path
from PIL import Image
from google import genai


def normalize_answer(text: str, answer_type: str) -> str:
    """Extracts and normalizes the core answer from an AI response."""
    if not text:
        return ""
    cleaned = text.strip()

    if answer_type == "integer":
        match = re.search(r"-?\d[\d,]*", cleaned)
        if match:
            return match.group(0).replace(",", "")
        return cleaned.lower()

    cleaned = re.sub(r"[^\w\s-]", "", cleaned).strip().lower()
    return cleaned


def grade_response(predicted_raw: str, ground_truth: str, answer_type: str) -> tuple[bool, str]:
    """Compares normalized AI prediction against verified ground truth."""
    pred_norm = normalize_answer(predicted_raw, answer_type)
    gt_norm = normalize_answer(ground_truth, answer_type)
    is_correct = pred_norm == gt_norm
    return is_correct, pred_norm


def classify_failure(task_type: str, difficulty: str, predicted_norm: str, ground_truth: str) -> str:
    """Categorizes why a multimodal model failed for analytical reporting."""
    if not predicted_norm:
        return "Empty / Unparseable Output"
    if task_type == "bar_chart":
        return "Close-Value / Rank Confusion" if difficulty == "hard" else "Bar Label Misalignment"
    if task_type == "shape_counting":
        return "Overlapping Object Miscount" if difficulty == "hard" else "Color-Shape Binding Error"
    if task_type == "table_lookup":
        return "Row-Column Alignment Shift"
    return "General Visual Reasoning Error"


def query_gemini(image_path: str, question: str, model_name: str = "gemini-3.5-flash-lite") -> tuple[str, str]:
    """Sends an image + question to the Gemini Vision API with automatic retry and fallback."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)
    img = Image.open(image_path)

    fallback_chain = [model_name, "gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"]
    # Deduplicate while preserving order
    models_to_try = list(dict.fromkeys(fallback_chain))
    last_err = None

    for candidate_model in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=[img, question],
                )
                text = response.text.strip() if response.text else ""
                return text, candidate_model
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    time.sleep(2 * (attempt + 1))
                elif "404" in err_str or "NOT_FOUND" in err_str:
                    break
                else:
                    raise
    raise last_err


def simulate_model_response(task: dict) -> str:
    """Simulates a realistic multimodal AI (for offline/no-key testing) with realistic failure modes."""
    rng = random.Random(task["task_id"])
    acc_prob = {"easy": 0.95, "medium": 0.80, "hard": 0.60}[task["difficulty"]]
    if rng.random() < acc_prob:
        return task["ground_truth"]

    if task["answer_type"] == "integer":
        gt_int = int(task["ground_truth"])
        return str(max(0, gt_int + rng.choice([-2, -1, 1, 2])))
    labels = task.get("metadata", {}).get("labels", ["Alpha", "Beta"])
    wrong_choices = [lbl for lbl in labels if lbl != task["ground_truth"]]
    return rng.choice(wrong_choices) if wrong_choices else "Unknown"


def evaluate_dataset(
    manifest_path: str = "generated_tasks/manifest.json",
    report_path: str = "generated_tasks/eval_report.json",
    model_name: str = "gemini-3.5-flash-lite",
    dry_run: bool = False,
) -> dict:
    """Runs evaluation across all tasks in manifest.json and generates an accuracy & failure report."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    results = []
    by_type = {}
    failure_breakdown = {}
    models_used = set()

    for task in tasks:
        t_type = task["task_type"]
        by_type.setdefault(t_type, {"total": 0, "passed": 0})
        by_type[t_type]["total"] += 1

        if dry_run:
            raw_pred = simulate_model_response(task)
            used_model = "simulated-vision-baseline"
        else:
            raw_pred, used_model = query_gemini(task["image_path"], task["question"], model_name=model_name)
            # Gentle pacing for free-tier rate limits
            time.sleep(1.0)

        models_used.add(used_model)
        passed, norm_pred = grade_response(raw_pred, task["ground_truth"], task["answer_type"])
        failure_reason = None

        if passed:
            by_type[t_type]["passed"] += 1
        else:
            failure_reason = classify_failure(t_type, task["difficulty"], norm_pred, task["ground_truth"])
            failure_breakdown[failure_reason] = failure_breakdown.get(failure_reason, 0) + 1

        results.append({
            "task_id": task["task_id"],
            "task_type": t_type,
            "difficulty": task["difficulty"],
            "model_used": used_model,
            "question": task["question"],
            "ground_truth": task["ground_truth"],
            "model_raw_output": raw_pred,
            "model_normalized": norm_pred,
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "failure_category": failure_reason,
        })

    total = len(tasks)
    passed_count = sum(1 for r in results if r["passed"])
    accuracy = round((passed_count / total) * 100, 2) if total else 0.0

    for t_type, stats in by_type.items():
        stats["accuracy_pct"] = round((stats["passed"] / stats["total"]) * 100, 2)

    report = {
        "model_evaluated": ", ".join(sorted(models_used)),
        "total_tasks": total,
        "passed_tasks": passed_count,
        "failed_tasks": total - passed_count,
        "overall_accuracy_pct": accuracy,
        "accuracy_by_task_type": by_type,
        "failure_mode_analysis": failure_breakdown,
        "detailed_results": results,
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report