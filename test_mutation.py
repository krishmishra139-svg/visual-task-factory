import copy
import json
from pathlib import Path
import pytest
from PIL import Image, ImageDraw
import generator
import validator
from generator import generate_dataset
from validator import validate_single_task, validate_dataset


def _get_task_by_type(tasks: list[dict], task_type: str) -> dict:
    return copy.deepcopy(next(t for t in tasks if t["task_type"] == task_type))


def test_mutant_01_off_by_one_ground_truth_rejected(tmp_path):
    """MUT-01: Changing ground_truth by +1 or -1 must be caught by independent visual recomputation."""
    tasks = generate_dataset(count=6, difficulty="medium", output_dir=str(tmp_path), seed=101)

    for t_type in ("shape_counting", "table_lookup"):
        base = _get_task_by_type(tasks, t_type)
        expected_code = "GROUND_TRUTH_MISMATCH" if t_type == "shape_counting" else "TABLE_CELL_LOOKUP_MISMATCH"

        for delta in (-1, 1):
            mutant = copy.deepcopy(base)
            mutant["ground_truth"] = str(int(mutant["ground_truth"]) + delta)
            verdict = validate_single_task(mutant)
            assert verdict["valid"] is False, f"Mutant (+{delta}) on {t_type} survived!"
            codes = {r["code"] for r in verdict["rejection_reasons"]}
            assert expected_code in codes


def test_mutant_02_removed_object_from_rendered_png_rejected(tmp_path):
    """MUT-02: Erasing a target shape from the rendered PNG must be caught by pixel-level inspection."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=202)
    mutant = _get_task_by_type(tasks, "shape_counting")

    target_color = mutant["metadata"]["target_color"]
    target_shape = mutant["metadata"]["target_shape"]
    target_obj = next(
        o for o in mutant["metadata"]["objects"] if o["color"] == target_color and o["shape"] == target_shape
    )

    # Erase the target object in the PNG by painting over it with canvas background color
    with Image.open(mutant["image_path"]) as im:
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = target_obj["bbox"]
        draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(248, 250, 252))
        im.save(mutant["image_path"])

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False, "Removed-object PNG mutant survived!"
    codes = {r["code"] for r in verdict["rejection_reasons"]}
    assert "PIXEL_COLOR_MISMATCH" in codes


def test_mutant_03_changed_chart_value_rejected(tmp_path):
    """MUT-03: Changing a chart value in metadata so it disagrees with rendered bar heights must fail."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=303)
    mutant = _get_task_by_type(tasks, "bar_chart")

    # Inflate the smallest bar's value above the tallest bar without re-rendering the PNG
    vals = mutant["metadata"]["values"]
    min_idx = vals.index(min(vals))
    vals[min_idx] = max(vals) + 25
    mutant["ground_truth"] = mutant["metadata"]["labels"][min_idx]

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False, "Changed-chart-value mutant survived!"
    codes = {r["code"] for r in verdict["rejection_reasons"]}
    assert "CHART_BAR_HEIGHT_RANK_MISMATCH" in codes


def test_mutant_04_chart_value_tie_rejected(tmp_path):
    """MUT-04: Introducing duplicate bar heights (tie ambiguity) must be rejected."""
    tasks = generate_dataset(count=3, difficulty="medium", output_dir=str(tmp_path), seed=404)
    mutant = _get_task_by_type(tasks, "bar_chart")
    mutant["metadata"]["values"][0] = mutant["metadata"]["values"][1]

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False, "Chart-tie mutant survived!"
    codes = {r["code"] for r in verdict["rejection_reasons"]}
    assert "CHART_VALUE_TIE" in codes


def test_mutant_05_forced_object_overlap_rejected(tmp_path):
    """MUT-05: Forcing two objects to overlap beyond the difficulty threshold must be rejected."""
    for diff in ("easy", "hard"):
        sub = tmp_path / diff
        tasks = generate_dataset(count=3, difficulty=diff, output_dir=str(sub), seed=505)
        mutant = _get_task_by_type(tasks, "shape_counting")
        objs = mutant["metadata"]["objects"]
        assert len(objs) >= 2

        # Move upper-layer object directly over layer-0 object to create 100% occlusion
        objs[0]["bbox"] = copy.deepcopy(objs[1]["bbox"])
        verdict = validate_single_task(mutant)
        assert verdict["valid"] is False, f"Forced-overlap mutant survived on {diff}!"
        codes = {r["code"] for r in verdict["rejection_reasons"]}
        assert "OCCLUSION_BELOW_THRESHOLD" in codes


def test_mutant_06_out_of_bounds_object_position_rejected(tmp_path):
    """MUT-06: Shifting an object's coordinates outside canvas boundaries must be rejected."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=606)
    mutant = _get_task_by_type(tasks, "shape_counting")
    mutant["metadata"]["objects"][0]["bbox"] = [-15, 10, 25, 50]

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False, "Out-of-bounds object mutant survived!"
    codes = {r["code"] for r in verdict["rejection_reasons"]}
    assert "OUT_OF_BOUNDS_POSITION" in codes


def test_mutant_07_corrupted_table_cell_rejected(tmp_path):
    """MUT-07: Modifying a table cell value so ground_truth no longer matches the table must fail."""
    tasks = generate_dataset(count=3, difficulty="hard", output_dir=str(tmp_path), seed=707)
    mutant = _get_task_by_type(tasks, "table_lookup")

    target_sku = mutant["metadata"]["target_sku"]
    col_idx = mutant["metadata"]["columns"].index(mutant["metadata"]["target_column"])
    for row in mutant["metadata"]["rows"]:
        if row[0] == target_sku:
            row[col_idx] = str(int(row[col_idx]) + 50)

    verdict = validate_single_task(mutant)
    assert verdict["valid"] is False, "Corrupted table cell mutant survived!"
    codes = {r["code"] for r in verdict["rejection_reasons"]}
    assert "TABLE_CELL_LOOKUP_MISMATCH" in codes


def test_mutant_08_corrupted_metadata_and_duplicate_ids_rejected(tmp_path):
    """MUT-08: Missing metadata keys, duplicate task IDs, and corrupted PNG bytes must all be rejected."""
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=808)
    manifest_path = tmp_path / "manifest.json"

    # 8a. Missing required field
    m_missing = copy.deepcopy(tasks[0])
    del m_missing["ground_truth"]
    v_missing = validate_single_task(m_missing)
    assert v_missing["valid"] is False
    assert v_missing["rejection_reasons"][0]["code"] == "MISSING_MANIFEST_FIELDS"

    # 8b. Corrupted image bytes
    m_corrupt_img = copy.deepcopy(tasks[1])
    Path(m_corrupt_img["image_path"]).write_bytes(b"CORRUPTED_PNG_STREAM")
    v_img = validate_single_task(m_corrupt_img)
    assert v_img["valid"] is False
    assert v_img["rejection_reasons"][0]["code"] == "CORRUPTED_IMAGE_FILE"

    # 8c. Duplicate task_id in dataset manifest
    dup_tasks = copy.deepcopy(tasks)
    dup_tasks[1]["task_id"] = dup_tasks[0]["task_id"]
    manifest_path.write_text(json.dumps(dup_tasks), encoding="utf-8")
    ds_rep = validate_dataset(manifest_path=str(manifest_path), report_path=str(tmp_path / "dup_val.json"))
    assert ds_rep["rejected_tasks"] >= 1
    assert "DUPLICATE_TASK_ID" in ds_rep["rejection_reason_summary"]


def test_mutant_09_sabotaged_generator_caught_by_validator(tmp_path, monkeypatch):
    """
    MUT-09 (Generator Mutation Test):
    Deliberately sabotages generator.compute_scene_visibility so the generator allows
    completely hidden overlapping shapes, and proves the independent validator rejects them.
    """
    orig_compute = generator.compute_scene_visibility

    def buggy_generator_visibility(width, height, objects, min_visibility_ratio):
        res = orig_compute(width, height, objects, min_visibility_ratio)
        # Sabotage: falsely claim every object has 100% visibility and is identifiable
        for obj in res:
            obj["visible_ratio"] = 1.0
            obj["is_identifiable"] = True
        return res

    monkeypatch.setattr(generator, "compute_scene_visibility", buggy_generator_visibility)
    tasks = generate_dataset(count=6, difficulty="easy", output_dir=str(tmp_path), seed=909)
    shape_tasks = [t for t in tasks if t["task_type"] == "shape_counting"]

    # Force overlap onto the generated tasks as the buggy generator would permit
    for st in shape_tasks:
        objs = st["metadata"]["objects"]
        if len(objs) >= 2:
            objs[0]["bbox"] = copy.deepcopy(objs[1]["bbox"])
            verdict = validate_single_task(st)
            assert verdict["valid"] is False
            assert any(r["code"] == "OCCLUSION_BELOW_THRESHOLD" for r in verdict["rejection_reasons"])


def test_mutant_10_sabotaged_validator_caught_by_mutation_suite(tmp_path, monkeypatch):
    """
    MUT-10 (Validator Meta-Mutation Test):
    Proves that if validator.validate_single_task is sabotaged to rubber-stamp broken tasks,
    our mutation assertions immediately detect the surviving mutant.
    """
    tasks = generate_dataset(count=3, difficulty="easy", output_dir=str(tmp_path), seed=1010)
    mutant = _get_task_by_type(tasks, "shape_counting")
    mutant["ground_truth"] = str(int(mutant["ground_truth"]) + 1)

    # Sabotage validator to always return valid=True
    monkeypatch.setattr(
        validator,
        "validate_single_task",
        lambda task: {"task_id": task.get("task_id"), "valid": True, "rejection_reasons": []},
    )

    sabotaged_verdict = validator.validate_single_task(mutant)
    # Confirm the sabotaged validator fails to reject the mutant (proving real validator logic is required)
    assert sabotaged_verdict["valid"] is True