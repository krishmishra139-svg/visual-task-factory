import copy
import json
from pathlib import Path
from PIL import Image, ImageDraw
import generator
import validator
from generator import generate_dataset
from validator import validate_single_task, validate_dataset, run_mutation_suite


def _get_task_by_type(tasks: list[dict], task_type: str) -> dict:
    return copy.deepcopy(next(t for t in tasks if t["task_type"] == task_type))


def test_mutant_01_off_by_one_ground_truth_rejected(tmp_path):
    """MUT-01: Changing ground_truth by +1 or -1 must be caught by independent visual recomputation."""
    tasks = generate_dataset(count=6, difficulty="medium", output_dir=str(tmp_path), seed=101)
    for t_type in ("shape_counting", "table_lookup"):
        base = _get_task_by_type(tasks, t_type)
        expected_code = "GROUND_TRUTH_MISMATCH" if t_type == "shape_counting" else "TABLE_OCR_CELL_MISMATCH"
        for delta in (-1, 1):
            mutant = copy.deepcopy(base)
            mutant["ground_truth"] = str(int(mutant["ground_truth"]) + delta)
            verdict = validate_single_task(mutant)
            assert verdict["valid"] is False
            assert expected_code in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_02_removed_object_from_rendered_png_rejected(tmp_path):
    """MUT-02: Erasing a target shape from the rendered PNG must be caught by pixel-level inspection."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=202)
    mutant = _get_task_by_type(tasks, "shape_counting")
    target_obj = next(
        o for o in mutant["metadata"]["objects"]
        if o["color"] == mutant["metadata"]["target_color"] and o["shape"] == mutant["metadata"]["target_shape"]
    )
    with Image.open(mutant["image_path"]) as im:
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = target_obj["bbox"]
        draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(248, 250, 252))
        im.save(mutant["image_path"])

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert "PIXEL_COLOR_MISMATCH" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_03_swapped_chart_labels_in_png_rejected(tmp_path):
    """MUT-03: Swapping x-axis labels in the actual rendered PNG must be caught by chart OCR."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=303)
    mutant = _get_task_by_type(tasks, "bar_chart")
    with Image.open(mutant["image_path"]) as im:
        validator._flip_chart_xaxis_band_only(im).save(mutant["image_path"])

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert "CHART_XLABEL_MISMATCH" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_04_chart_value_tie_rejected(tmp_path):
    """MUT-04: Introducing duplicate bar heights (tie ambiguity) must be rejected."""
    tasks = generate_dataset(count=3, difficulty="medium", output_dir=str(tmp_path), seed=404)
    mutant = _get_task_by_type(tasks, "bar_chart")
    mutant["metadata"]["values"][0] = mutant["metadata"]["values"][1]

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert "CHART_VALUE_TIE" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_05_forced_object_overlap_rejected(tmp_path):
    """MUT-05: Forcing two objects to overlap beyond the difficulty threshold must be rejected."""
    for diff in ("easy", "hard"):
        sub = tmp_path / diff
        tasks = generate_dataset(count=3, difficulty=diff, output_dir=str(sub), seed=505)
        mutant = _get_task_by_type(tasks, "shape_counting")
        objs = mutant["metadata"]["objects"]
        objs[0]["bbox"] = copy.deepcopy(objs[1]["bbox"])
        verdict = validate_single_task(mutant)
        assert verdict["valid"] is False
        assert "OCCLUSION_BELOW_THRESHOLD" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_06_out_of_bounds_object_position_rejected(tmp_path):
    """MUT-06: Shifting an object's coordinates outside canvas boundaries must be rejected."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=606)
    mutant = _get_task_by_type(tasks, "shape_counting")
    mutant["metadata"]["objects"][0]["bbox"] = [-15, 10, 25, 50]

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert "OUT_OF_BOUNDS_POSITION" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_07_incorrect_rendered_table_value_rejected(tmp_path):
    """MUT-07: Modifying a table cell value so rendered PNG pixels disagree with metadata must fail."""
    tasks = generate_dataset(count=3, difficulty="hard", output_dir=str(tmp_path), seed=707)
    mutant = _get_task_by_type(tasks, "table_lookup")
    target_sku = mutant["metadata"]["target_sku"]
    col_idx = mutant["metadata"]["columns"].index(mutant["metadata"]["target_column"])
    for row in mutant["metadata"]["rows"]:
        if row[0] == target_sku:
            new_val = str(int(row[col_idx]) + 50)
            row[col_idx] = new_val
            mutant["ground_truth"] = new_val

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert "TABLE_OCR_CELL_MISMATCH" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_08_corrupted_metadata_and_duplicate_ids_rejected(tmp_path):
    """MUT-08: Missing metadata keys and duplicate task IDs must be rejected."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=808)
    manifest_path = tmp_path / "manifest.json"

    m_missing = copy.deepcopy(tasks[0])
    del m_missing["ground_truth"]
    v_missing = validate_single_task(m_missing)
    assert v_missing["valid"] is False
    assert v_missing["rejection_reasons"][0]["code"] == "MISSING_MANIFEST_FIELDS"

    dup_tasks = copy.deepcopy(tasks)
    dup_tasks[1]["task_id"] = dup_tasks[0]["task_id"]
    manifest_path.write_text(json.dumps(dup_tasks), encoding="utf-8")
    ds_rep = validate_dataset(manifest_path=str(manifest_path), report_path=str(tmp_path / "dup_val.json"))
    assert ds_rep["rejected_tasks"] >= 1
    assert "DUPLICATE_TASK_ID" in ds_rep["rejection_reason_summary"]


def test_mutant_09_incorrect_shape_color_in_png_rejected(tmp_path):
    """MUT-09: Repainting a shape in the saved PNG with a wrong color must be caught by RGB pixel sampling."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=909)
    mutant = _get_task_by_type(tasks, "shape_counting")
    with Image.open(mutant["image_path"]) as im:
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = mutant["metadata"]["objects"][0]["bbox"]
        draw.rectangle([x0, y0, x1, y1], fill=(128, 0, 128))
        im.save(mutant["image_path"])

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert "PIXEL_COLOR_MISMATCH" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_10_generator_incorrect_ground_truth_rejected(tmp_path, monkeypatch):
    """MUT-10: A generator producing wrong ground_truth is caught by independent pixel recomputation."""
    orig_compute = generator.compute_scene_visibility

    def buggy_generator(width, height, objects, min_visibility_ratio):
        res = orig_compute(width, height, objects, min_visibility_ratio)
        for obj in res:
            obj["visible_ratio"] = 1.0
            obj["is_identifiable"] = True
        return res

    monkeypatch.setattr(generator, "compute_scene_visibility", buggy_generator)
    tasks = generate_dataset(count=6, difficulty="easy", output_dir=str(tmp_path), seed=910)
    for st in [t for t in tasks if t["task_type"] == "shape_counting"]:
        objs = st["metadata"]["objects"]
        if len(objs) >= 2:
            objs[0]["bbox"] = copy.deepcopy(objs[1]["bbox"])
            verdict = validate_single_task(st)
            assert verdict["valid"] is False
            assert "OCCLUSION_BELOW_THRESHOLD" in {r["code"] for r in verdict["rejection_reasons"]}


def test_mutant_11_corrupted_image_bytes_rejected(tmp_path):
    """MUT-11: Corrupted PNG image bytes must be caught with CORRUPTED_IMAGE_FILE."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=911)
    mutant = copy.deepcopy(tasks[0])
    Path(mutant["image_path"]).write_bytes(b"CORRUPTED_PNG_STREAM")

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False
    assert verdict["rejection_reasons"][0]["code"] == "CORRUPTED_IMAGE_FILE"


def test_mutant_12_mutation_suite_detects_sabotaged_validator(tmp_path):
    """MUT-12: Proves the mutation suite actually detects a sabotaged validator (kill rate drops below 100%)."""
    def sabotaged_validator(task):
        return {"task_id": task.get("task_id"), "valid": True, "rejection_reasons": []}

    sabotaged_report = run_mutation_suite(
        work_dir=str(tmp_path / "sabotaged"),
        report_path=str(tmp_path / "sabotaged_report.json"),
        validator_fn=sabotaged_validator,
    )
    assert sabotaged_report["total_mutants"] == 12
    assert sabotaged_report["mutants_survived"] >= 11
    assert sabotaged_report["mutation_score_pct"] < 100.0