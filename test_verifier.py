import json
from pathlib import Path
from generator import generate_dataset
from evaluator import grade_response, evaluate_dataset


def test_generator_creates_valid_manifest(tmp_path):
    """Verifies synthetic images and ground-truth answers are generated cleanly."""
    tasks = generate_dataset(count=6, difficulty="medium", output_dir=str(tmp_path), seed=101)
    assert len(tasks) == 6
    manifest = tmp_path / "manifest.json"
    assert manifest.exists()
    for t in tasks:
        assert Path(t["image_path"]).exists()
        assert t["ground_truth"] != ""


def test_grader_accepts_valid_formats():
    """Verifies normalization handles whitespace, punctuation, and number formatting."""
    assert grade_response("  Alpha. ", "Alpha", "exact_string")[0] is True
    assert grade_response("The answer is 1,250 units", "1250", "integer")[0] is True


def test_mutation_verifier_catches_wrong_answers():
    """Mutation test: proves deliberately broken/hallucinated answers always score False (0.0)."""
    assert grade_response("Beta", "Alpha", "exact_string")[0] is False
    assert grade_response("999", "1250", "integer")[0] is False
    assert grade_response("", "Alpha", "exact_string")[0] is False


def test_end_to_end_dry_run_pipeline(tmp_path):
    """Verifies full end-to-end pipeline execution and report generation."""
    tasks = generate_dataset(count=6, difficulty="hard", output_dir=str(tmp_path), seed=7)
    manifest = tmp_path / "manifest.json"
    report_file = tmp_path / "report.json"
    report = evaluate_dataset(manifest_path=str(manifest), report_path=str(report_file), dry_run=True)
    assert report_file.exists()
    assert report["total_tasks"] == 6
    assert 0.0 <= report["overall_accuracy_pct"] <= 100.0