import json
from pathlib import Path
import pytest
from PIL import Image, UnidentifiedImageError
from generator import generate_dataset
from evaluator import grade_response, evaluate_dataset, query_gemini, compare_models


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
    """Verifies non-overlapping shapes, tie-free bar charts, and valid manifest schema."""
    generate_dataset(count=12, difficulty="hard", output_dir=str(tmp_path), seed=101)
    validated = validate_manifest_schema(tmp_path / "manifest.json")
    assert len(validated) == 12

    for t in validated:
        if t["task_type"] == "bar_chart":
            vals = t["metadata"]["values"]
            assert len(vals) == len(set(vals)), "Bar chart values must be strictly unique (no ties)"
        if t["task_type"] == "shape_counting":
            assert t["metadata"]["non_overlapping_verified"] is True
            assert int(t["ground_truth"]) >= 1


def test_grader_accepts_valid_formats():
    """Verifies normalization handles whitespace, punctuation, and number formatting."""
    assert grade_response("  Alpha. ", "Alpha", "exact_string")[0] is True
    assert grade_response("The answer is 1,250 units", "1250", "integer")[0] is True


def test_mutation_catches_wrong_and_invalid_responses():
    """Mutation test: proves wrong, hallucinated, empty, and conflicting numeric responses always score False."""
    assert grade_response("Beta", "Alpha", "exact_string")[0] is False
    assert grade_response("999", "1250", "integer")[0] is False
    assert grade_response("5 objects, but my final answer is 7", "5", "integer")[0] is False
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
    """Verifies clean error handling when API key is missing."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=11)
    img_path = str(tmp_path / "task_001_bar.png")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        query_gemini(img_path, "Which bar is tallest?")


def test_multi_provider_adapters_receive_identical_inputs(tmp_path, monkeypatch):
    """Verifies Gemini, OpenAI, and Anthropic adapters receive identical image & question payloads."""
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

    def fake_openai(img, q, model_name="gpt-6.1-terra"):
        seen_calls.append(("openai", model_name, img, q))
        return {
            "provider": "openai",
            "model_id": model_name,
            "text": "Alpha",
            "latency_ms": 520.0,
            "token_usage": {"input_tokens": 510, "output_tokens": 2},
            "error": None,
        }

    def fake_anthropic(img, q, model_name="claude-sonnet-5-5"):
        seen_calls.append(("anthropic", model_name, img, q))
        return {
            "provider": "anthropic",
            "model_id": model_name,
            "text": "Alpha",
            "latency_ms": 480.0,
            "token_usage": {"input_tokens": 495, "output_tokens": 2},
            "error": None,
        }

    monkeypatch.setattr("evaluator.query_gemini", fake_gemini)
    monkeypatch.setattr("evaluator.query_openai", fake_openai)
    monkeypatch.setattr("evaluator.query_anthropic", fake_anthropic)

    comp_path = str(tmp_path / "comparison.json")
    summary = compare_models(
        manifest_path=manifest,
        models=["gemini-3.5-flash-lite", "gpt-6.1-terra", "claude-sonnet-5-5"],
        comparison_path=comp_path,
        dry_run=False,
    )
    assert len(summary["models_compared"]) == 3

    gemini_inputs = [(img, q) for p, _, img, q in seen_calls if p == "gemini"]
    openai_inputs = [(img, q) for p, _, img, q in seen_calls if p == "openai"]
    anthropic_inputs = [(img, q) for p, _, img, q in seen_calls if p == "anthropic"]
    assert gemini_inputs == openai_inputs == anthropic_inputs


def test_end_to_end_dry_run_pipeline(tmp_path):
    """Verifies full end-to-end pipeline execution and report generation."""
    generate_dataset(count=6, difficulty="hard", output_dir=str(tmp_path), seed=7)
    manifest = tmp_path / "manifest.json"
    report_file = tmp_path / "report.json"
    report = evaluate_dataset(manifest_path=str(manifest), report_path=str(report_file), dry_run=True)
    assert report_file.exists()
    assert report["total_tasks"] == 6
    assert 0.0 <= report["overall_accuracy_pct"] <= 100.0