import copy
import json
import math
import re
from pathlib import Path
from PIL import Image, ImageDraw, UnidentifiedImageError
from generator import (
    DIFFICULTY_SHAPE_SPECS,
    PALETTE_HARD_CLUTTER,
    PALETTE_STANDARD,
    _shape_pixel_mask,
    compute_scene_visibility,
    generate_dataset,
)


def _color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def _lookup_expected_rgb(color_name: str) -> tuple[int, int, int] | None:
    if color_name in PALETTE_STANDARD:
        return PALETTE_STANDARD[color_name]
    if color_name in PALETTE_HARD_CLUTTER:
        return PALETTE_HARD_CLUTTER[color_name]
    return None


def validate_shape_task_visually(task: dict, img: Image.Image) -> tuple[bool, list[dict], str]:
    """
    Independently validates a rendered shape_counting PNG:
      1. Object bounds, visibility, and occlusion (recomputes layer pixel masks)
      2. Object positions & rendered pixel colors (samples actual PNG pixels)
      3. Image-to-question consistency (target color/shape in question matches scene)
      4. Ground-truth count recomputed solely from visually verified objects
    """
    meta = task.get("metadata", {})
    diff = task.get("difficulty", "easy")
    spec = DIFFICULTY_SHAPE_SPECS.get(diff)
    if not spec:
        return False, [{"code": "INVALID_DIFFICULTY", "detail": f"Unknown difficulty '{diff}'"}], ""

    width, height = img.size
    rgb_img = img.convert("RGB")
    pixels = rgb_img.load()
    objects = meta.get("objects", [])
    if not objects:
        return False, [{"code": "EMPTY_SCENE_METADATA", "detail": "No objects recorded in metadata"}], ""

    reasons = []

    # 1. Verify all bounding boxes lie cleanly inside canvas bounds
    for obj in objects:
        x0, y0, x1, y1 = obj["bbox"]
        if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height or x1 <= x0 or y1 <= y0:
            reasons.append({
                "code": "OUT_OF_BOUNDS_POSITION",
                "detail": f"{obj['object_id']} bbox {obj['bbox']} exceeds canvas ({width}x{height})",
            })

    if reasons:
        return False, reasons, ""

    # 2. Independently recompute pixel-level occlusion and minimum visibility
    min_vis = spec["min_visibility_ratio"]
    rechecked = compute_scene_visibility(width, height, objects, min_visibility_ratio=min_vis)

    masks = [_shape_pixel_mask(width, height, obj["shape"], obj["bbox"]) for obj in rechecked]
    visually_verified_objects = []

    for idx, obj in enumerate(rechecked):
        if not obj["is_identifiable"] or obj["visible_ratio"] < min_vis:
            reasons.append({
                "code": "OCCLUSION_BELOW_THRESHOLD",
                "detail": f"{obj['object_id']} visible_ratio={obj['visible_ratio']} < required {min_vis}",
            })
            continue

        # 3. Sample unoccluded interior pixels in the actual PNG to verify rendered color & presence
        own_pixels = masks[idx]
        occluding = set()
        for upper in range(idx + 1, len(rechecked)):
            occluding |= masks[upper]
        visible_px = list(own_pixels - occluding)

        expected_rgb = _lookup_expected_rgb(obj["color"])
        if expected_rgb is None:
            reasons.append({
                "code": "UNKNOWN_OBJECT_COLOR",
                "detail": f"{obj['object_id']} uses unknown color '{obj['color']}'",
            })
            continue

        matching_px = sum(1 for (x, y) in visible_px if _color_distance(pixels[x, y], expected_rgb) < 45.0)
        pixel_match_ratio = matching_px / max(1, len(visible_px))
        if pixel_match_ratio < 0.55:
            reasons.append({
                "code": "PIXEL_COLOR_MISMATCH",
                "detail": (
                    f"{obj['object_id']} ({obj['color']} {obj['shape']}) only matched expected RGB "
                    f"on {pixel_match_ratio:.1%} of visible pixels"
                ),
            })
        else:
            visually_verified_objects.append(obj)

    # 4. Validate image-to-question consistency
    q_match = re.search(r"How many ([a-z]+) ([a-z]+)s are visible", task.get("question", ""), re.IGNORECASE)
    if not q_match:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Could not parse target color/shape from question: '{task.get('question')}'",
        })
        return False, reasons, ""

    q_color = q_match.group(1).lower()
    q_shape = q_match.group(2).lower()
    if q_color != meta.get("target_color") or q_shape != meta.get("target_shape"):
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": (
                f"Question asks for '{q_color} {q_shape}', metadata specifies "
                f"'{meta.get('target_color')} {meta.get('target_shape')}'"
            ),
        })

    # 5. Independently recompute ground-truth count from visually verified PNG objects
    recomputed_count = sum(
        1 for o in visually_verified_objects if o["color"] == q_color and o["shape"] == q_shape
    )
    if recomputed_count < 1:
        reasons.append({
            "code": "ZERO_VISIBLE_TARGETS",
            "detail": f"No visually verified '{q_color} {q_shape}' found in rendered image",
        })

    if str(recomputed_count) != str(task.get("ground_truth")):
        reasons.append({
            "code": "GROUND_TRUTH_MISMATCH",
            "detail": f"Manifest ground_truth={task.get('ground_truth')} != visually verified count={recomputed_count}",
        })

    return len(reasons) == 0, reasons, str(recomputed_count)


def validate_bar_chart_visually(task: dict, img: Image.Image) -> tuple[bool, list[dict], str]:
    """
    Independently validates a rendered bar_chart PNG:
      1. Extracts painted blue bar columns directly from PNG pixels and measures pixel heights
      2. Verifies bar count and strictly monotonic rank alignment against metadata values
      3. Verifies image-to-question consistency (highest vs. lowest) and recomputes ground truth
    """
    meta = task.get("metadata", {})
    labels = meta.get("labels", [])
    values = meta.get("values", [])
    reasons = []

    if len(labels) != len(values) or len(values) < 2:
        return False, [{"code": "INVALID_CHART_METADATA", "detail": "Labels/values length mismatch"}], ""

    if len(values) != len(set(values)):
        reasons.append({
            "code": "CHART_VALUE_TIE",
            "detail": f"Duplicate values present in chart: {values}",
        })

    rgb_img = img.convert("RGB")
    w, h = rgb_img.size
    px = rgb_img.load()
    bar_targets = [(43, 108, 176), (49, 130, 206)]  # #2b6cb0 and #3182ce

    col_heights = []
    for x in range(w):
        blue_y = [
            y for y in range(h)
            if min(_color_distance(px[x, y], bt) for bt in bar_targets) < 35.0
        ]
        col_heights.append((max(blue_y) - min(blue_y) + 1) if len(blue_y) >= 8 else 0)

    rendered_bar_heights = []
    in_bar = False
    current_slice = []
    for ch in col_heights:
        if ch > 0:
            in_bar = True
            current_slice.append(ch)
        elif in_bar:
            if len(current_slice) >= 6:
                rendered_bar_heights.append(max(current_slice))
            current_slice = []
            in_bar = False
    if in_bar and len(current_slice) >= 6:
        rendered_bar_heights.append(max(current_slice))

    if len(rendered_bar_heights) != len(values):
        reasons.append({
            "code": "CHART_BAR_COUNT_MISMATCH",
            "detail": f"Detected {len(rendered_bar_heights)} rendered bars in PNG, expected {len(values)}",
        })
    else:
        for i in range(len(values)):
            for j in range(len(values)):
                if values[i] > values[j] and not (rendered_bar_heights[i] > rendered_bar_heights[j]):
                    reasons.append({
                        "code": "CHART_BAR_HEIGHT_RANK_MISMATCH",
                        "detail": (
                            f"Value {labels[i]}={values[i]} > {labels[j]}={values[j]}, "
                            f"but rendered bar px {rendered_bar_heights[i]} <= {rendered_bar_heights[j]}"
                        ),
                    })
                    break

    q_lower = task.get("question", "").lower()
    if "highest" in q_lower:
        recomputed_gt = labels[values.index(max(values))]
    elif "lowest" in q_lower:
        recomputed_gt = labels[values.index(min(values))]
    else:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Chart question missing 'highest' or 'lowest': '{task.get('question')}'",
        })
        return False, reasons, ""

    if recomputed_gt != task.get("ground_truth"):
        reasons.append({
            "code": "GROUND_TRUTH_MISMATCH",
            "detail": f"Manifest ground_truth='{task.get('ground_truth')}' != recomputed '{recomputed_gt}'",
        })

    return len(reasons) == 0, reasons, recomputed_gt


def validate_table_lookup_visually(task: dict, img: Image.Image) -> tuple[bool, list[dict], str]:
    """
    Independently validates a rendered table_lookup PNG:
      1. Verifies non-blank rendered table content in the PNG (ink density check)
      2. Verifies unique SKU keys and exact row-column cell lookup against original data
      3. Verifies question SKU & column name match the rendered table
    """
    meta = task.get("metadata", {})
    cols = meta.get("columns", [])
    rows = meta.get("rows", [])
    reasons = []

    gray = img.convert("L")
    w, h = gray.size
    gpx = gray.load()
    dark_pixels = sum(1 for y in range(h) for x in range(w) if gpx[x, y] < 200)
    ink_ratio = dark_pixels / max(1, w * h)
    if ink_ratio < 0.015:
        reasons.append({
            "code": "TABLE_GRID_BLANK_REGION",
            "detail": f"Rendered table PNG has insufficient visual ink density ({ink_ratio:.4f})",
        })

    q = task.get("question", "")
    m = re.search(r"What is the ([A-Za-z]+) value for (SKU-\d+)\?", q)
    if not m:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Unparseable table question: '{q}'",
        })
        return False, reasons, ""

    q_col, q_sku = m.group(1), m.group(2)
    if q_col not in cols:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Question column '{q_col}' not found in table columns {cols}",
        })
        return False, reasons, ""

    matching_rows = [r for r in rows if r and r[0] == q_sku]
    if len(matching_rows) != 1:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Expected exactly 1 row for '{q_sku}', found {len(matching_rows)}",
        })
        return False, reasons, ""

    col_idx = cols.index(q_col)
    recomputed_gt = str(matching_rows[0][col_idx])
    if recomputed_gt != str(task.get("ground_truth")):
        reasons.append({
            "code": "TABLE_CELL_LOOKUP_MISMATCH",
            "detail": f"Manifest ground_truth='{task.get('ground_truth')}' != cell value '{recomputed_gt}'",
        })

    return len(reasons) == 0, reasons, recomputed_gt


def validate_single_task(task: dict) -> dict:
    """Runs independent visual validation on one task and returns a structured verdict with rejection reasons."""
    required_keys = {"task_id", "task_type", "difficulty", "image_path", "question", "ground_truth", "answer_type"}
    missing = sorted(required_keys - set(task.keys()))
    if missing:
        return {
            "task_id": task.get("task_id", "UNKNOWN"),
            "valid": False,
            "recomputed_ground_truth": "",
            "rejection_reasons": [{"code": "MISSING_MANIFEST_FIELDS", "detail": f"Missing keys: {missing}"}],
        }

    img_path = Path(task["image_path"])
    if not img_path.exists():
        return {
            "task_id": task["task_id"],
            "valid": False,
            "recomputed_ground_truth": "",
            "rejection_reasons": [{"code": "MISSING_IMAGE_FILE", "detail": f"File not found: {img_path}"}],
        }

    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as img:
            t_type = task["task_type"]
            if t_type == "shape_counting":
                ok, reasons, recomputed = validate_shape_task_visually(task, img)
            elif t_type == "bar_chart":
                ok, reasons, recomputed = validate_bar_chart_visually(task, img)
            elif t_type == "table_lookup":
                ok, reasons, recomputed = validate_table_lookup_visually(task, img)
            else:
                ok, reasons, recomputed = False, [{"code": "UNKNOWN_TASK_TYPE", "detail": t_type}], ""
    except (UnidentifiedImageError, OSError) as exc:
        return {
            "task_id": task["task_id"],
            "valid": False,
            "recomputed_ground_truth": "",
            "rejection_reasons": [{"code": "CORRUPTED_IMAGE_FILE", "detail": str(exc)}],
        }

    return {
        "task_id": task["task_id"],
        "task_type": task["task_type"],
        "difficulty": task["difficulty"],
        "valid": ok,
        "manifest_ground_truth": str(task["ground_truth"]),
        "recomputed_ground_truth": recomputed,
        "rejection_reasons": reasons,
    }


def validate_dataset(
    manifest_path: str = "generated_tasks/manifest.json",
    report_path: str = "generated_tasks/validation_report.json",
    clean_manifest_path: str | None = None,
) -> dict:
    """
    Validates every task in a manifest independently from rendered PNGs.
    Records explicit rejection reasons for every rejected task and optionally writes a verified-only manifest.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    seen_ids = set()
    accepted_tasks = []
    rejected_records = []
    reason_counts = {}

    for task in tasks:
        tid = task.get("task_id", "UNKNOWN")
        if tid in seen_ids:
            verdict = {
                "task_id": tid,
                "task_type": task.get("task_type"),
                "difficulty": task.get("difficulty"),
                "valid": False,
                "manifest_ground_truth": str(task.get("ground_truth", "")),
                "recomputed_ground_truth": "",
                "rejection_reasons": [{"code": "DUPLICATE_TASK_ID", "detail": f"Duplicate task_id '{tid}'"}],
            }
        else:
            seen_ids.add(tid)
            verdict = validate_single_task(task)

        if verdict["valid"]:
            accepted_tasks.append(task)
        else:
            rejected_records.append(verdict)
            for r in verdict["rejection_reasons"]:
                code = r["code"]
                reason_counts[code] = reason_counts.get(code, 0) + 1

    if clean_manifest_path:
        Path(clean_manifest_path).parent.mkdir(parents=True, exist_ok=True)
        with open(clean_manifest_path, "w", encoding="utf-8") as f:
            json.dump(accepted_tasks, f, indent=2)

    report = {
        "manifest_inspected": manifest_path,
        "total_tasks": len(tasks),
        "accepted_tasks": len(accepted_tasks),
        "rejected_tasks": len(rejected_records),
        "pass_rate_pct": round((len(accepted_tasks) / len(tasks)) * 100, 2) if tasks else 0.0,
        "rejection_reason_summary": reason_counts,
        "rejected_task_details": rejected_records,
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def run_mutation_suite(
    work_dir: str = "mutation_audit_tmp",
    report_path: str = "submission_artifacts/mutation_testing_report.json",
) -> dict:
    """
    Executes a deterministic 8-mutant benchmark against validate_single_task
    and outputs a verifiable mutation score report (Mutants Killed / Total Mutants).
    """
    base_dir = Path(work_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    clean_tasks = generate_dataset(count=6, difficulty="easy", output_dir=str(base_dir / "clean"), seed=4242)

    shape_base = copy.deepcopy(next(t for t in clean_tasks if t["task_type"] == "shape_counting"))
    bar_base = copy.deepcopy(next(t for t in clean_tasks if t["task_type"] == "bar_chart"))
    table_base = copy.deepcopy(next(t for t in clean_tasks if t["task_type"] == "table_lookup"))

    mutants = []

    # MUT-01: Off-by-one ground truth (+1)
    m1 = copy.deepcopy(shape_base)
    m1["ground_truth"] = str(int(m1["ground_truth"]) + 1)
    mutants.append(("MUT-01_off_by_one_ground_truth", m1, "GROUND_TRUTH_MISMATCH"))

    # MUT-02: Remove rendered object from PNG pixels
    m2 = copy.deepcopy(shape_base)
    m2_img = base_dir / "m2_removed_obj.png"
    with Image.open(m2["image_path"]) as im:
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = m2["metadata"]["objects"][0]["bbox"]
        draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(248, 250, 252))
        im.save(m2_img)
    m2["image_path"] = str(m2_img)
    mutants.append(("MUT-02_removed_object_from_png", m2, "PIXEL_COLOR_MISMATCH"))

    # MUT-03: Change chart value without re-rendering bar heights
    m3 = copy.deepcopy(bar_base)
    vals = m3["metadata"]["values"]
    min_i = vals.index(min(vals))
    vals[min_i] = max(vals) + 20
    m3["ground_truth"] = m3["metadata"]["labels"][min_i]
    mutants.append(("MUT-03_changed_chart_value", m3, "CHART_BAR_HEIGHT_RANK_MISMATCH"))

    # MUT-04: Introduce bar chart tie
    m4 = copy.deepcopy(bar_base)
    m4["metadata"]["values"][0] = m4["metadata"]["values"][1]
    mutants.append(("MUT-04_chart_value_tie", m4, "CHART_VALUE_TIE"))

    # MUT-05: Force two non-overlapping objects to overlap 100%
    m5 = copy.deepcopy(shape_base)
    m5["metadata"]["objects"][0]["bbox"] = copy.deepcopy(m5["metadata"]["objects"][1]["bbox"])
    mutants.append(("MUT-05_forced_object_overlap", m5, "OCCLUSION_BELOW_THRESHOLD"))

    # MUT-06: Out-of-bounds object position
    m6 = copy.deepcopy(shape_base)
    m6["metadata"]["objects"][0]["bbox"] = [-10, -10, 20, 20]
    mutants.append(("MUT-06_out_of_bounds_position", m6, "OUT_OF_BOUNDS_POSITION"))

    # MUT-07: Corrupt table cell lookup answer
    m7 = copy.deepcopy(table_base)
    m7["ground_truth"] = str(int(m7["ground_truth"]) + 99)
    mutants.append(("MUT-07_corrupted_table_answer", m7, "TABLE_CELL_LOOKUP_MISMATCH"))

    # MUT-08: Corrupt task metadata (delete ground_truth key)
    m8 = copy.deepcopy(shape_base)
    del m8["ground_truth"]
    mutants.append(("MUT-08_corrupted_task_metadata", m8, "MISSING_MANIFEST_FIELDS"))

    results = []
    killed = 0
    for name, payload, expected_code in mutants:
        verdict = validate_single_task(payload)
        detected_codes = [r["code"] for r in verdict["rejection_reasons"]]
        is_killed = (not verdict["valid"]) and (expected_code in detected_codes)
        if is_killed:
            killed += 1
        results.append({
            "mutant_id": name,
            "expected_rejection_code": expected_code,
            "detected_rejection_codes": detected_codes,
            "killed": is_killed,
        })

    total = len(mutants)
    report = {
        "total_mutants": total,
        "mutants_killed": killed,
        "mutants_survived": total - killed,
        "mutation_score_pct": round((killed / total) * 100, 2),
        "mutant_results": results,
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report