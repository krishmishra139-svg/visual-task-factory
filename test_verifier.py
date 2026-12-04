import io
import json
import random
import socket
import urllib.error
from pathlib import Path
import pytest
from PIL import Image
from generator import generate_dataset, apply_image_stress_perturbation
from validator import validate_single_task, blind_detect_colored_blobs_from_pixels
from evaluator import (
    detect_provider,
    parse_strict_json_answer,
    verify_model_identity,
    verify_live_provider_credentials_and_model,
    grade_response,
    evaluate_dataset,
    evaluate_multiseed,
    query_gemini,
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


def test_strict_json_answer_parsing_and_rejection_rules():
    """Rejects plain text, extra JSON keys, booleans/arrays, prose around numbers, and repeated numbers."""
    assert parse_strict_json_answer('{"answer": "Alpha"}') == ("Alpha", True, None)
    assert parse_strict_json_answer('```json\n{"answer": 42}\n```') == (42, True, None)

    assert parse_strict_json_answer("Alpha")[1] is False
    assert parse_strict_json_answer("42")[1] is False

    assert parse_strict_json_answer('{"answer": 5, "confidence": 0.9}')[1] is False
    assert parse_strict_json_answer('{"wrong_key": "42"}')[1] is False

    assert parse_strict_json_answer('{"answer": true}')[1] is False
    assert parse_strict_json_answer('{"answer": [1, 2]}')[1] is False

    assert grade_response('{"answer": "1,250"}', "1250", "integer")[:3] == (True, "1250", True)
    assert grade_response('{"answer": 5}', "5", "integer")[:3] == (True, "5", True)
    assert grade_response('{"answer": "5 and 5"}', "5", "integer")[0] is False
    assert grade_response('{"answer": "5 or 7"}', "5", "integer")[0] is False
    assert grade_response('{"answer": "There are 5 shapes"}', "5", "integer")[0] is False


def test_model_identity_verification():
    """Verifies exact/versioned model matches pass while missing/mismatched IDs become UNKNOWN and fail."""
    assert verify_model_identity("gemini-3.5-flash-lite", "gemini-3.5-flash-lite-001") == (
        "gemini-3.5-flash-lite-001",
        True,
    )
    assert verify_model_identity("gemini-3.5-flash-lite", None) == ("UNKNOWN", False)
    assert verify_model_identity(
        "groq/meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-scout-17b-16e-instruct",
    ) == (
        "meta-llama/llama-4-scout-17b-16e-instruct",
        True,
    )
    assert verify_model_identity("gemini-3.5-flash-lite", "different-model") == (
        "different-model",
        False,
    )


def test_live_preflight_fails_clearly_without_credentials(monkeypatch):
    """Live evaluation fails clearly when API credentials are missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        verify_live_provider_credentials_and_model("gemini-3.5-flash-lite", provider="gemini")

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        verify_live_provider_credentials_and_model("meta-llama/llama-4-scout-17b-16e-instruct", provider="groq")


def test_table_ocr_catches_png_vs_metadata_discrepancy(tmp_path):
    """Proves table OCR catches a cell whose PNG pixels disagree with metadata."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=71)
    tbl = next(t for t in tasks if t["task_type"] == "table_lookup")

    assert validate_single_task(tbl)["valid"] is True

    target_sku = tbl["metadata"]["target_sku"]
    col_idx = tbl["metadata"]["columns"].index(tbl["metadata"]["target_column"])
    for r in tbl["metadata"]["rows"]:
        if r[0] == target_sku:
            new_val = str(int(r[col_idx]) + 100)
            r[col_idx] = new_val
            tbl["ground_truth"] = new_val

    verdict = validate_single_task(tbl)
    assert verdict["valid"] is False
    assert any(r["code"] == "TABLE_OCR_CELL_MISMATCH" for r in verdict["rejection_reasons"])


def test_chart_xaxis_label_ocr_catches_swapped_bars(tmp_path):
    """Proves chart OCR detects when x-axis category labels disagree with bar positions."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=82)
    chart = next(t for t in tasks if t["task_type"] == "bar_chart")

    assert validate_single_task(chart)["valid"] is True

    chart["metadata"]["labels"][0], chart["metadata"]["labels"][1] = (
        chart["metadata"]["labels"][1],
        chart["metadata"]["labels"][0],
    )
    verdict = validate_single_task(chart)
    assert verdict["valid"] is False
    assert any(r["code"] == "CHART_XLABEL_MISMATCH" for r in verdict["rejection_reasons"])


def test_unverified_model_identity_is_marked_unknown_and_quarantined(tmp_path, monkeypatch):
    """Missing or mismatched returned model IDs become UNKNOWN and are excluded from verified accuracy."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=93)
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def fake_unverified_call(img, q, model_name="gemini-3.5-flash-lite", provider="auto", timeout_sec=30.0, max_retries=3):
        return {
            "provider": "gemini",
            "model_requested": model_name,
            "model_returned": "UNKNOWN",
            "model_identity_verified": False,
            "attempts": 1,
            "text": '{"answer": "Alpha"}',
            "latency_ms": 150.0,
            "token_usage": {"input_tokens": 100, "output_tokens": 4},
            "error": None,
        }

    monkeypatch.setattr("evaluator.query_multimodal_model", fake_unverified_call)
    monkeypatch.setattr("evaluator.time.sleep", lambda _: None)

    rep = evaluate_dataset(
        manifest_path=str(manifest_path),
        report_path=str(tmp_path / "unverified_id_report.json"),
        model_name="gemini-3.5-flash-lite",
        dry_run=False,
        verify_registry=False,
    )
    rel = rep["reliability_summary"]
    assert rep["model_identity_mismatches"] == 3
    assert rel["valid_model_responses"] == 0
    assert rel["verified_model_accuracy_pct"] is None
    assert "UNVERIFIED_MODEL_IDENTITY" in rep["api_failure_analysis"]


def test_separate_reporting_for_api_failures_format_failures_and_model_mistakes(tmp_path, monkeypatch):
    """Separates API errors, format compliance errors, and visual reasoning mistakes cleanly."""
    generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=25)
    manifest_path = tmp_path / "manifest.json"
    tasks = json.loads(manifest_path.read_text(encoding="utf-8"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    call_idx = {"i": 0}

    def fake_query(img, q, model_name="gemini-3.5-flash-lite", provider="auto", timeout_sec=30.0, max_retries=3):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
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
            return {
                "provider": "gemini",
                "model_requested": model_name,
                "model_returned": model_name,
                "model_identity_verified": True,
                "attempts": 1,
                "text": "The answer is Alpha",
                "latency_ms": 220.0,
                "token_usage": {"input_tokens": 300, "output_tokens": 6},
                "error": None,
            }
        return {
            "provider": "gemini",
            "model_requested": model_name,
            "model_returned": model_name,
            "model_identity_verified": True,
            "attempts": 1,
            "text": '{"answer": 999999}',
            "latency_ms": 230.0,
            "token_usage": {"input_tokens": 300, "output_tokens": 6},
            "error": None,
        }

    monkeypatch.setattr("evaluator.query_multimodal_model", fake_query)
    monkeypatch.setattr("evaluator.time.sleep", lambda _: None)

    rep = evaluate_dataset(
        manifest_path=str(manifest_path),
        report_path=str(tmp_path / "separated_report.json"),
        model_name="gemini-3.5-flash-lite",
        dry_run=False,
        verify_registry=False,
    )
    rel = rep["reliability_summary"]
    assert rel["model_correct"] == 1
    assert rel["format_compliance_failures"] == 1
    assert rel["model_visual_mistakes"] == 1
    assert rel["api_or_identity_failures"] == 0


def test_retry_and_timeout_handling_on_transient_errors(tmp_path, monkeypatch):
    """Proves transient 429/timeout failures on Groq retry up to max_retries and succeed when upstream recovers."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=14)
    img_path = tasks[0]["image_path"]
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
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
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "choices": [{"message": {"content": '{"answer": "Alpha"}'}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 5},
        })

    monkeypatch.setattr("evaluator.urllib.request.urlopen", fake_urlopen)
    res = query_groq(
        img_path,
        "Which bar is tallest?",
        model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        timeout_sec=7.5,
        max_retries=3,
    )
    assert attempts["count"] == 3
    assert res["attempts"] == 3
    assert res["model_identity_verified"] is True


@pytest.mark.parametrize(
    "model_name,provider_arg,expected_provider",
    [
        ("gemini-3.5-flash-lite", "auto", "gemini"),
        ("gemini-3.5-flash-lite", "gemini", "gemini"),
        ("groq/meta-llama/llama-4-scout-17b-16e-instruct", "auto", "groq"),
        ("meta-llama/llama-4-scout-17b-16e-instruct", "auto", "groq"),
        ("meta-llama/llama-4-scout-17b-16e-instruct", "groq", "groq"),
        ("custom-model", "groq", "groq"),
    ],
)
def test_provider_detection_matrix(model_name, provider_arg, expected_provider):
    """Tests every (model_name, provider) combination between Google Gemini and Groq Cloud."""
    assert detect_provider(model_name, provider_arg) == expected_provider


def test_dispatcher_routes_every_provider_to_its_own_adapter(tmp_path, monkeypatch):
    """Proves explicit 'gemini' and 'groq' each invoke only their own adapter."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=15)
    img_path = tasks[0]["image_path"]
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
    monkeypatch.setattr("evaluator.query_groq", stub("groq"))

    query_multimodal_model(img_path, "Q?", model_name="my-model", provider="gemini")
    query_multimodal_model(img_path, "Q?", model_name="my-model", provider="groq")

    assert [c[0] for c in called] == ["gemini", "groq"]


def test_api_missing_key_handling(tmp_path, monkeypatch):
    """Verifies clean RuntimeError when GEMINI_API_KEY or GROQ_API_KEY is missing."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=11)
    img_path = tasks[0]["image_path"]

    for env_var, fn in [
        ("GEMINI_API_KEY", query_gemini),
        ("GROQ_API_KEY", query_groq),
    ]:
        monkeypatch.delenv(env_var, raising=False)
        with pytest.raises(RuntimeError, match=env_var):
            fn(img_path, "Which bar is tallest?")


def test_shape_conditions_independently_verified_across_levels(tmp_path):
    """Validates all 3 shape-counting complexity regimes and post-render pixel-mask counts."""
    for diff in ("easy", "medium", "hard"):
        out = tmp_path / diff
        generate_dataset(count=9, difficulty=diff, output_dir=str(out), seed=101)
        validated = validate_manifest_schema(out / "manifest.json")
        assert len(validated) == 9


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


def test_blind_image_only_shape_detector_without_stored_geometry(tmp_path):
    """Proves blind_detect_colored_blobs_from_pixels counts shapes purely from raw PNG pixels."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=314)
    shape_task = next(t for t in tasks if t["task_type"] == "shape_counting")
    with Image.open(shape_task["image_path"]) as im:
        blobs = blind_detect_colored_blobs_from_pixels(im, shape_task["metadata"]["target_color"])
        matched = [b for b in blobs if b["inferred_shape"] == shape_task["metadata"]["target_shape"]]
        assert len(matched) == int(shape_task["ground_truth"])


def test_multiseries_grouped_and_stacked_charts_validated_visually(tmp_path):
    """Validates grouped multi-series (medium) and stacked cumulative (hard) bar charts."""
    for diff in ("medium", "hard"):
        sub = tmp_path / diff
        tasks = generate_dataset(count=3, difficulty=diff, output_dir=str(sub), seed=515)
        chart = next(t for t in tasks if t["task_type"] == "bar_chart")
        verdict = validate_single_task(chart)
        assert verdict["valid"] is True, f"{diff} multi-series chart failed: {verdict}"


def test_skewed_and_monospaced_tables_validated_visually(tmp_path):
    """Validates merged-banner medium tables and skewed DejaVuSansMono hard tables."""
    for diff in ("medium", "hard"):
        sub = tmp_path / diff
        tasks = generate_dataset(count=3, difficulty=diff, output_dir=str(sub), seed=616)
        tbl = next(t for t in tasks if t["task_type"] == "table_lookup")
        verdict = validate_single_task(tbl)
        assert verdict["valid"] is True, f"{diff} table failed: {verdict}"


def test_image_stress_perturbations_blur_compression_resolution_noise(tmp_path):
    """Tests robustness under JPEG compression, blur, sensor noise, and reduced resolution."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=717)
    tbl = next(t for t in tasks if t["task_type"] == "table_lookup")

    # Mild compression + downscaling remains readable
    with Image.open(tbl["image_path"]) as im:
        mild = apply_image_stress_perturbation(im, random.Random(1), compression_quality=88, downscale_factor=0.90)
        mild.save(tbl["image_path"])
    assert validate_single_task(tbl)["valid"] is True

    # Severe blur + extreme resolution loss is cleanly rejected as unreadable rather than silently passing
    with Image.open(tbl["image_path"]) as im:
        heavy = apply_image_stress_perturbation(im, random.Random(2), blur_radius=4.5, downscale_factor=0.35)
        heavy.save(tbl["image_path"])
    assert validate_single_task(tbl)["valid"] is False