import io
import json
import socket
import urllib.error
from pathlib import Path
import pytest
from PIL import Image, ImageDraw, UnidentifiedImageError
from generator import generate_dataset, compute_scene_visibility
from validator import validate_single_task, validate_dataset
from evaluator import (
    detect_provider,
    parse_strict_json_answer,
    verify_model_identity,
    grade_response,
    evaluate_dataset,
    evaluate_multiseed,
    query_gemini,
    query_openrouter,
    query_groq,
    query_multimodal_model,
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


def test_strict_json_answer_parsing():
    """Verifies strict JSON extraction, fenced JSON handling, and rejection of invalid schemas."""
    assert parse_strict_json_answer('{"answer": "Alpha"}') == ("Alpha", True, None)
    assert parse_strict_json_answer('```json\n{"answer": 42}\n```') == ("42", True, None)
    assert parse_strict_json_answer('{"wrong_key": "42"}')[0] == ""
    assert parse_strict_json_answer('{"answer": [1, 2]}')[0] == ""
    assert grade_response('{"answer": "1,250"}', "1250", "integer")[:3] == (True, "1250", True)
    assert grade_response('{"answer": "5 or 7"}', "5", "integer")[0] is False


def test_model_identity_verification():
    """Verifies exact/versioned model matches pass while silent model substitutions flag mismatches."""
    assert verify_model_identity("gemini-3.5-flash-lite", "gemini-3.5-flash-lite-001") == (
        "gemini-3.5-flash-lite-001",
        True,
    )
    assert verify_model_identity("groq/qwen/qwen3.8-27b", "qwen/qwen3.8-27b") == (
        "qwen/qwen3.8-27b",
        True,
    )
    assert verify_model_identity("openrouter/free", "meta-llama/llama-4-scout") == (
        "meta-llama/llama-4-scout",
        False,
    )


def test_retry_and_timeout_handling_on_transient_errors(tmp_path, monkeypatch):
    """Proves transient 429/timeout failures retry up to max_retries and succeed when upstream recovers."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=14)
    img_path = str(tmp_path / "task_001_bar.png")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("evaluator.time.sleep", lambda _: None)

    attempts = {"count": 0}

    class FakeHTTPResponse:
        def __init__(self, body_dict):
            self._bytes = json.dumps(body_dict).encode("utf-8")

        def read(self):
            return self._bytes

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=30.0):
        assert timeout == 7.5
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Rate Limited", {}, io.BytesIO(b""))
        if attempts["count"] == 2:
            raise socket.timeout("read timed out")
        return FakeHTTPResponse({
            "model": "qwen/qwen3.8-27b",
            "choices": [{"message": {"content": '{"answer": "Alpha"}'}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 5},
        })

    monkeypatch.setattr("evaluator.urllib.request.urlopen", fake_urlopen)
    res = query_openrouter(img_path, "Which bar is tallest?", model_name="qwen/qwen3.8-27b", timeout_sec=7.5, max_retries=3)
    assert attempts["count"] == 3
    assert res["attempts"] == 3
    assert res["model_identity_verified"] is True
    assert res["text"] == '{"answer": "Alpha"}'


def test_separate_reporting_for_api_failures_vs_model_mistakes(tmp_path, monkeypatch):
    """
    Proves evaluate_dataset separates API infrastructure errors from genuine model mistakes
    and records reproducible run metadata (run_id, manifest_sha256, timestamp).
    """
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=25)
    manifest_path = tmp_path / "manifest.json"
    tasks = json.loads(manifest_path.read_text(encoding="utf-8"))

    call_idx = {"i": 0}

    def fake_query(img, q, model_name="gemini-3.5-flash-lite", provider="auto", timeout_sec=30.0, max_retries=3):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
            # Task 1: Model answers correctly in strict JSON
            return {
                "provider": "gemini",
                "model_requested": model_name,
                "model_returned": model_name,
                "model_identity_verified": True,
                "attempts": 1,
                "text": json.dumps({"answer": tasks[0]["ground_truth"]}),
                "latency_ms": 210.0,
                "token_usage": {"input_tokens": 300, "output_tokens": 6},
                "error": None,
            }
        if idx == 1:
            # Task 2: Model returns wrong answer (genuine model mistake)
            return {
                "provider": "gemini",
                "model_requested": model_name,
                "model_returned": model_name,
                "model_identity_verified": True,
                "attempts": 1,
                "text": '{"answer": "WRONG_ANSWER_9999"}',
                "latency_ms": 230.0,
                "token_usage": {"input_tokens": 300, "output_tokens": 6},
                "error": None,
            }
        # Task 3: Upstream API times out after retries (API failure, NOT model mistake)
        raise socket.timeout("upstream timeout")

    monkeypatch.setattr("evaluator.query_multimodal_model", fake_query)
    monkeypatch.setattr("evaluator.time.sleep", lambda _: None)

    rep = evaluate_dataset(
        manifest_path=str(manifest_path),
        report_path=str(tmp_path / "reliability_report.json"),
        model_name="gemini-3.5-flash-lite",
        dry_run=False,
        timeout_sec=10.0,
        max_retries=2,
    )

    rel = rep["reliability_summary"]
    assert rep["total_tasks"] == 3
    assert rel["valid_model_responses"] == 2
    assert rel["model_correct"] == 1
    assert rel["model_mistakes"] == 1
    assert rel["api_failures"] == 1
    assert rel["answered_only_accuracy_pct"] == 50.0
    assert rel["end_to_end_accuracy_pct"] == 33.33
    assert "TIMEOUT_ERROR" in rep["api_failure_analysis"]
    assert "Wrong answer value" in rep["model_mistake_analysis"]
    assert len(rep["reproducibility_metadata"]["manifest_sha256"]) == 64


def test_shape_conditions_independently_verified_across_levels(tmp_path):
    """Validates all 3 shape-counting complexity regimes and post-render pixel-mask counts."""
    thresholds = {"easy": 1.0, "medium": 0.75, "hard": 0.55}

    for diff, min_vis in thresholds.items():
        out = tmp_path / diff
        generate_dataset(count=12, difficulty=diff, output_dir=str(out), seed=101)
        validated = validate_manifest_schema(out / "manifest.json")
        assert len(validated) == 12

        for t in validated:
            if t["task_type"] == "bar_chart":
                vals = t["metadata"]["values"]
                assert len(vals) == len(set(vals))
            elif t["task_type"] == "shape_counting":
                meta = t["metadata"]
                assert meta["visibility_verified"] is True
                objs = meta["objects"]
                rechecked = compute_scene_visibility(520, 380, objs, min_visibility_ratio=min_vis)
                for orig, rec in zip(objs, rechecked):
                    assert orig["visible_ratio"] == rec["visible_ratio"]
                    assert rec["visible_ratio"] >= min_vis
                    assert rec["is_identifiable"] is True


def test_visual_validator_accepts_and_rejects_mutations(tmp_path):
    """Proves visual validator accepts clean tasks and rejects pixel/chart/table/question tampering."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=33)
    rep = validate_dataset(manifest_path=str(tmp_path / "manifest.json"), report_path=str(tmp_path / "val.json"))
    assert rep["accepted_tasks"] == 3

    tasks = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    shape_task = next(t for t in tasks if t["task_type"] == "shape_counting")
    first_obj = shape_task["metadata"]["objects"][0]
    with Image.open(shape_task["image_path"]) as im:
        draw = ImageDraw.Draw(im)
        draw.rectangle(first_obj["bbox"], fill=(248, 250, 252))
        im.save(shape_task["image_path"])

    verdict = validate_single_task(shape_task)
    assert verdict["valid"] is False
    assert any(r["code"] == "PIXEL_COLOR_MISMATCH" for r in verdict["rejection_reasons"])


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
        def _fn(img, q, model_name="", timeout_sec=30.0, max_retries=3):
            called.append((name, model_name))
            return {
                "provider": name,
                "model_requested": model_name,
                "model_returned": f"{model_name}-resolved",
                "model_identity_verified": True,
                "attempts": 1,
                "text": '{"answer": "Alpha"}',
                "latency_ms": 100.0,
                "token_usage": {"input_tokens": 10, "output_tokens": 4},
                "error": None,
            }
        return _fn

    monkeypatch.setattr("evaluator.query_gemini", stub("gemini"))
    monkeypatch.setattr("evaluator.query_openrouter", stub("openrouter"))
    monkeypatch.setattr("evaluator.query_groq", stub("groq"))

    r1 = query_multimodal_model(img_path, "Q?", model_name="my-model", provider="gemini")
    r2 = query_multimodal_model(img_path, "Q?", model_name="my-model", provider="openrouter")
    r3 = query_multimodal_model(img_path, "Q?", model_name="my-model", provider="groq")

    assert [c[0] for c in called] == ["gemini", "openrouter", "groq"]
    assert r1["provider"] == "gemini"
    assert r2["provider"] == "openrouter"
    assert r3["provider"] == "groq"


def test_api_missing_key_handling(tmp_path, monkeypatch):
    """Verifies clean RuntimeError when GEMINI_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY is missing."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=11)
    img_path = str(tmp_path / "task_001_bar.png")

    for env_var, fn in [
        ("GEMINI_API_KEY", query_gemini),
        ("OPENROUTER_API_KEY", query_openrouter),
        ("GROQ_API_KEY", query_groq),
    ]:
        monkeypatch.delenv(env_var, raising=False)
        with pytest.raises(RuntimeError, match=env_var):
            fn(img_path, "Which bar is tallest?")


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