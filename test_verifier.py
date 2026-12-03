import json
from pathlib import Path
import pytest
from PIL import Image, UnidentifiedImageError
from generator import generate_dataset, compute_scene_visibility
from evaluator import (
    detect_provider,
    grade_response,
    evaluate_dataset,
    evaluate_multiseed,
    query_gemini,
    query_openrouter,
    query_groq,
    query_multimodal_model,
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


def test_shape_conditions_independently_verified_across_levels(tmp_path):
    """
    Validates all 3 shape-counting complexity regimes:
      - easy:   non-overlapping (visible_ratio == 1.0)
      - medium: controlled overlap (visible_ratio >= 0.75)
      - hard:   partial occlusion & clutter (visible_ratio >= 0.55)
    And verifies ground_truth matches independent post-render pixel-mask counts.
    """
    thresholds = {"easy": 1.0, "medium": 0.75, "hard": 0.55}

    for diff, min_vis in thresholds.items():
        out = tmp_path / diff
        generate_dataset(count=12, difficulty=diff, output_dir=str(out), seed=101)
        validated = validate_manifest_schema(out / "manifest.json")
        assert len(validated) == 12

        for t in validated:
            if t["task_type"] == "bar_chart":
                vals = t["metadata"]["values"]
                assert len(vals) == len(set(vals)), "Bar chart values must be strictly unique"
            elif t["task_type"] == "shape_counting":
                meta = t["metadata"]
                assert meta["visibility_verified"] is True
                objs = meta["objects"]
                assert len(objs) == meta["total_objects_rendered"]

                # Re-compute pixel-mask occlusion independently from stored bounding boxes
                rechecked = compute_scene_visibility(520, 380, objs, min_visibility_ratio=min_vis)
                for orig, rec in zip(objs, rechecked):
                    assert orig["visible_ratio"] == rec["visible_ratio"]
                    assert rec["visible_ratio"] >= min_vis
                    assert rec["is_identifiable"] is True
                    if diff == "easy":
                        assert rec["visible_ratio"] == 1.0

                recomputed_gt = sum(
                    1
                    for o in rechecked
                    if o["is_identifiable"]
                    and o["color"] == meta["target_color"]
                    and o["shape"] == meta["target_shape"]
                )
                assert int(t["ground_truth"]) == recomputed_gt


def test_occluded_object_excluded_from_identifiable_count():
    """Proves completely hidden objects are flagged is_identifiable=False and never counted as visible."""
    scene = [
        {"object_id": "obj_01", "shape": "square", "color": "red", "bbox": [100, 100, 140, 140], "layer_order": 0},
        {"object_id": "obj_02", "shape": "square", "color": "blue", "bbox": [90, 90, 150, 150], "layer_order": 1},
    ]
    checked = compute_scene_visibility(300, 300, scene, min_visibility_ratio=0.55)
    assert checked[0]["visible_area_px"] == 0
    assert checked[0]["visible_ratio"] == 0.0
    assert checked[0]["is_identifiable"] is False
    assert checked[1]["is_identifiable"] is True


def test_deterministic_seed_reproducibility(tmp_path):
    """Verifies identical seeds generate identical tasks and ground truths while distinct seeds diverge."""
    tasks_a = generate_dataset(count=9, difficulty="hard", output_dir=str(tmp_path / "a"), seed=42)
    tasks_b = generate_dataset(count=9, difficulty="hard", output_dir=str(tmp_path / "b"), seed=42)
    tasks_c = generate_dataset(count=9, difficulty="hard", output_dir=str(tmp_path / "c"), seed=99)

    assert [(t["question"], t["ground_truth"]) for t in tasks_a] == [
        (t["question"], t["ground_truth"]) for t in tasks_b
    ]
    assert [(t["question"], t["ground_truth"]) for t in tasks_a] != [
        (t["question"], t["ground_truth"]) for t in tasks_c
    ]


@pytest.mark.parametrize(
    "model_name,provider_arg,expected_provider",
    [
        ("gemini-3.5-flash-lite", "auto", "gemini"),
        ("gemini-3.5-flash-lite", "gemini", "gemini"),
        ("openrouter/free", "auto", "openrouter"),
        ("nvidia/nemotron-3.5-super-vl:free", "auto", "openrouter"),
        ("custom-model", "openrouter", "openrouter"),
        ("groq/qwen/qwen3.8-27b", "auto", "groq"),
        ("qwen/qwen3.8-27b", "groq", "groq"),
        ("custom-model", "groq", "groq"),
    ],
)
def test_provider_detection_matrix(model_name, provider_arg, expected_provider):
    """Tests every (model_name, provider) combination to prevent silent misrouting."""
    assert detect_provider(model_name, provider_arg) == expected_provider


def test_dispatcher_routes_every_provider_to_its_own_adapter(tmp_path, monkeypatch):
    """Proves explicit 'gemini', 'openrouter', and 'groq' each invoke only their own adapter."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=15)
    img_path = str(tmp_path / "task_001_bar.png")
    called = []

    def stub(name):
        def _fn(img, q, model_name=""):
            called.append((name, model_name))
            return {
                "provider": name,
                "model_requested": model_name,
                "model_id": f"{model_name}-resolved",
                "text": "Alpha",
                "latency_ms": 100.0,
                "token_usage": {"input_tokens": 10, "output_tokens": 1},
                "error": None,
            }
        return _fn

    monkeypatch.setattr("evaluator.query_gemini", stub("gemini"))
    monkeypatch.setattr("evaluator.query_openrouter", stub("openrouter"))
    monkeypatch.setattr("evaluator.query_groq", stub("groq"))

    r1 = query_multimodal_model(img_path, "Q?", model_name="my-model", provider="gemini")
    r2 = query_multimodal_model(img_path, "Q?", model_name="my-model", provider="openrouter")
    r3 = query_multimodal_model(img_path, "Q?", model_name="my-model", provider="groq")
    r4 = query_multimodal_model(img_path, "Q?", model_name="openrouter/free", provider="auto")
    r5 = query_multimodal_model(img_path, "Q?", model_name="groq/qwen/qwen3.8-27b", provider="auto")

    assert [c[0] for c in called] == ["gemini", "openrouter", "groq", "openrouter", "groq"]
    assert r2["provider"] == "openrouter"
    assert r2["model_id"] == "my-model-resolved"
    assert r3["provider"] == "groq"


def test_api_failure_and_missing_key_handling(tmp_path, monkeypatch):
    """Verifies clean RuntimeError when GEMINI_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY is missing."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=11)
    img_path = str(tmp_path / "task_001_bar.png")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        query_gemini(img_path, "Which bar is tallest?")

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        query_openrouter(img_path, "Which bar is tallest?")

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        query_groq(img_path, "Which bar is tallest?")


def test_grader_and_mutation_checks(tmp_path):
    """Verifies normalization, conflicting numeric rejection, and manifest corruption detection."""
    assert grade_response("  Alpha. ", "Alpha", "exact_string")[0] is True
    assert grade_response("The answer is 1,250 units", "1250", "integer")[0] is True
    assert grade_response("My first answer is 5, but the correct answer is 7", "5", "integer")[0] is False
    assert grade_response("", "Alpha", "exact_string")[0] is False

    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=5)
    manifest_file = tmp_path / "manifest.json"
    tasks = json.loads(manifest_file.read_text(encoding="utf-8"))
    Path(tasks[0]["image_path"]).write_bytes(b"CORRUPT")
    with pytest.raises((UnidentifiedImageError, OSError)):
        validate_manifest_schema(manifest_file)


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
    low, high = summary["pooled_ci_95_pct"]
    assert 0.0 <= low <= high <= 100.0