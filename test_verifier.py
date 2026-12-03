import json
from pathlib import Path
import pytest
from PIL import Image, UnidentifiedImageError
from generator import generate_dataset
from evaluator import (
    grade_response,
    evaluate_dataset,
    evaluate_multiseed,
    query_gemini,
    query_groq,
    compare_models,
)


def validate_manifest_schema(manifest_path: Path) -> list[dict]:
    """Strict manifest integrity verifier catching missing fields, duplicate IDs, and missing/corrupted images."""
    tasks = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_keys = {
        "task_id",
        "task_type",
        "difficulty",
        "image_path",
        "question",
        "ground_truth",
        "answer_type",
    }
    seen_ids = set()

    for task in tasks:
        missing = required_keys - set(task.keys())
        if missing:
            raise ValueError(f"Missing required manifest fields: {missing}")
        if task["task_id"] in seen_ids:
            raise ValueError(f"Duplicate task_id detected: {task['task_id']}")
        seen_ids.add(task["task_id"])

        img_path = Path(task["image_path"])
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image file: {img_path}")
        with Image.open(img_path) as im:
            im.verify()

    return tasks


def test_generator_creates_valid_unambiguous_tasks(tmp_path):
    """Verifies strictly non-overlapping shapes across all difficulties, tie-free bar charts, and valid schema."""
    for diff in ("easy", "medium", "hard"):
        out = tmp_path / diff
        generate_dataset(count=12, difficulty=diff, output_dir=str(out), seed=101)
        validated = validate_manifest_schema(out / "manifest.json")
        assert len(validated) == 12

        for t in validated:
            if t["task_type"] == "bar_chart":
                vals = t["metadata"]["values"]
                assert len(vals) == len(set(vals)), "Bar chart values must be strictly unique (no ties)"
            if t["task_type"] == "shape_counting":
                assert t["metadata"]["non_overlapping_verified"] is True
                assert int(t["ground_truth"]) >= 1


def test_deterministic_seed_reproducibility(tmp_path):
    """Verifies identical seeds generate identical tasks and ground truths while distinct seeds diverge."""
    run_a = tmp_path / "seed42_a"
    run_b = tmp_path / "seed42_b"
    run_c = tmp_path / "seed99"

    tasks_a = generate_dataset(count=9, difficulty="hard", output_dir=str(run_a), seed=42)
    tasks_b = generate_dataset(count=9, difficulty="hard", output_dir=str(run_b), seed=42)
    tasks_c = generate_dataset(count=9, difficulty="hard", output_dir=str(run_c), seed=99)

    assert [(t["question"], t["ground_truth"]) for t in tasks_a] == [
        (t["question"], t["ground_truth"]) for t in tasks_b
    ]
    assert [(t["question"], t["ground_truth"]) for t in tasks_a] != [
        (t["question"], t["ground_truth"]) for t in tasks_c
    ]


def test_grader_accepts_valid_formats():
    """Verifies normalization handles whitespace, punctuation, JSON output, and number formatting."""
    assert grade_response("  Alpha. ", "Alpha", "exact_string")[0] is True
    assert grade_response("The answer is 1,250 units", "1250", "integer")[0] is True
    assert grade_response('{"answer": "42"}', "42", "integer")[0] is True


def test_mutation_catches_wrong_and_invalid_responses():
    """Mutation test: proves wrong, hallucinated, empty, and conflicting numeric responses always score False."""
    assert grade_response("Beta", "Alpha", "exact_string")[0] is False
    assert grade_response("999", "1250", "integer")[0] is False
    assert grade_response("My first answer is 5, but the correct answer is 7", "5", "integer")[0] is False
    assert grade_response("I cannot tell from the image", "12", "integer")[0] is False
    assert grade_response("", "Alpha", "exact_string")[0] is False


def test_mutation_catches_missing_and_corrupted_images(tmp_path):
    """Mutation test: proves verifier rejects missing or corrupted image files."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=5)
    manifest_file = tmp_path / "manifest.json"
    tasks = json.loads(manifest_file.read_text(encoding="utf-8"))

    Path(tasks[0]["image_path"]).write_bytes(b"NOT_A_VALID_PNG_HEADER")
    with pytest.raises((UnidentifiedImageError, OSError)):
        validate_manifest_schema(manifest_file)

    Path(tasks[0]["image_path"]).unlink()
    with pytest.raises(FileNotFoundError):
        validate_manifest_schema(manifest_file)


def test_mutation_catches_duplicate_ids_and_missing_fields(tmp_path):
    """Mutation test: proves verifier catches corrupted manifests (duplicate IDs & missing keys)."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=9)
    manifest_file = tmp_path / "manifest.json"
    tasks = json.loads(manifest_file.read_text(encoding="utf-8"))

    tasks[1]["task_id"] = tasks[0]["task_id"]
    manifest_file.write_text(json.dumps(tasks), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate task_id"):
        validate_manifest_schema(manifest_file)

    del tasks[1]["ground_truth"]
    manifest_file.write_text(json.dumps(tasks), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required manifest fields"):
        validate_manifest_schema(manifest_file)


def test_api_failure_and_missing_key_handling(tmp_path, monkeypatch):
    """Verifies clean error handling when GEMINI_API_KEY or GROQ_API_KEY is missing."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=11)
    img_path = str(tmp_path / "task_001_bar.png")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        query_gemini(img_path, "Which bar is tallest?")

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        query_groq(img_path, "Which bar is tallest?")


def test_multi_provider_adapters_receive_identical_inputs(tmp_path, monkeypatch):
    """Verifies Google Gemini and Groq adapters receive identical image & question payloads."""
    generate_dataset(count=3, difficulty="hard", output_dir=str(tmp_path), seed=21)
    manifest = str(tmp_path / "manifest.json")
    seen_calls = []

    def fake_gemini(img, q, model_name="gemini-3.5-flash-lite"):
        seen_calls.append(("gemini", model_name, img, q))
        return {
            "provider": "google-gemini",
            "model_id": model_name,
            "text": "Alpha",
            "latency_ms": 410.0,
            "token_usage": {"input_tokens": 500, "output_tokens": 2},
            "error": None,
        }

    def fake_groq(img, q, model_name="qwen/qwen3.8-27b"):
        seen_calls.append(("groq", model_name, img, q))
        return {
            "provider": "groq",
            "model_id": model_name,
            "text": "Alpha",
            "latency_ms": 540.0,
            "token_usage": {"input_tokens": 2048, "output_tokens": 2},
            "error": None,
        }

    monkeypatch.setattr("evaluator.query_gemini", fake_gemini)
    monkeypatch.setattr("evaluator.query_groq", fake_groq)

    comp_path = str(tmp_path / "comparison.json")
    summary = compare_models(
        manifest_path=manifest,
        models=["gemini-3.5-flash-lite", "qwen/qwen3.8-27b"],
        comparison_path=comp_path,
        dry_run=False,
    )
    assert len(summary["models_compared"]) == 2

    gemini_inputs = [(img, q) for p, _, img, q in seen_calls if p == "gemini"]
    groq_inputs = [(img, q) for p, _, img, q in seen_calls if p == "groq"]
    assert gemini_inputs == groq_inputs


def test_multiseed_statistical_pipeline(tmp_path):
    """Verifies multi-seed evaluation computes mean, standard deviation, and 95% confidence intervals."""
    report_file = tmp_path / "multiseed.json"
    summary = evaluate_multiseed(
        seeds=[42, 101],
        easy_per_seed=3,
        medium_per_seed=3,
        hard_per_seed=3,
        output_dir=str(tmp_path / "runs"),
        report_path=str(report_file),
        dry_run=True,
    )
    assert report_file.exists()
    assert summary["total_tasks_evaluated"] == 18
    assert len(summary["per_seed_runs"]) == 2
    low, high = summary["pooled_ci_95_pct"]
    assert 0.0 <= low <= high <= 100.0