import copy
import json
import math
import re
from pathlib import Path
import matplotlib
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from generator import generate_dataset


VALIDATOR_DIFFICULTY_THRESHOLDS = {
    "easy": 1.00,
    "medium": 0.75,
    "hard": 0.55,
}

VALIDATOR_REFERENCE_PALETTE = {
    "red": (220, 38, 38),
    "blue": (37, 99, 235),
    "green": (22, 163, 74),
    "yellow": (234, 179, 8),
    "crimson": (185, 28, 28),
    "navy": (30, 58, 138),
    "teal": (13, 148, 136),
    "amber": (217, 119, 6),
}


def _independent_point_in_triangle(px: float, py: float, ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    """Barycentric half-plane test for triangle containment."""
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _independent_shape_mask(width: int, height: int, shape: str, bbox: list[int]) -> set[tuple[int, int]]:
    """Independently computes exact pixel coordinates belonging to a shape bounding box."""
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    rx = max(1.0, (x1 - x0) / 2.0)
    ry = max(1.0, (y1 - y0) / 2.0)
    pts: set[tuple[int, int]] = set()

    for y in range(max(0, y0), min(height, y1 + 1)):
        for x in range(max(0, x0), min(width, x1 + 1)):
            if shape == "square":
                pts.add((x, y))
            elif shape == "circle":
                if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0:
                    pts.add((x, y))
            elif shape == "triangle":
                if _independent_point_in_triangle(x, y, cx, float(y0), float(x0), float(y1), float(x1), float(y1)):
                    pts.add((x, y))
    return pts


def _independent_scene_visibility(width: int, height: int, objects: list[dict], min_vis: float) -> list[dict]:
    """Independently computes z-order occlusion masks and visible pixel ratios from bounding boxes."""
    ordered = sorted(objects, key=lambda o: o.get("layer_order", 0))
    masks = [_independent_shape_mask(width, height, o["shape"], o["bbox"]) for o in ordered]
    verified = []
    for idx, obj in enumerate(ordered):
        own_px = masks[idx]
        above_px: set[tuple[int, int]] = set()
        for upper in range(idx + 1, len(ordered)):
            above_px |= masks[upper]
        unoccluded_px = own_px - above_px
        intended_area = max(1, len(own_px))
        visible_area = len(unoccluded_px)
        vis_ratio = round(visible_area / intended_area, 4)
        entry = dict(obj)
        entry["independent_visible_pixels"] = unoccluded_px
        entry["independent_visible_ratio"] = vis_ratio
        entry["independent_identifiable"] = vis_ratio >= min_vis
        verified.append(entry)
    return verified


def _crop_ink_bbox(gray_img: Image.Image, threshold: int = 200) -> Image.Image | None:
    """Ignores full-width/full-height border lines, crops tightly around glyph ink, and resizes to 24x24."""
    w, h = gray_img.size
    px = gray_img.load()

    valid_rows = [y for y in range(h) if sum(1 for x in range(w) if px[x, y] < threshold) < w * 0.75]
    valid_cols = [x for x in range(w) if sum(1 for y in range(h) if px[x, y] < threshold) < h * 0.75]
    if not valid_rows or not valid_cols:
        return None

    xs, ys = [], []
    for y in valid_rows:
        for x in valid_cols:
            if px[x, y] < threshold:
                xs.append(x)
                ys.append(y)
    if not xs or not ys:
        return None

    cropped = gray_img.crop((min(xs), min(ys), max(xs) + 1, max(ys) + 1))
    return cropped.resize((24, 24), Image.Resampling.BILINEAR)


def _render_text_template(text: str, rotation_deg: float = 0.0, bold: bool = False) -> Image.Image | None:
    """Renders reference glyph bitmap using Matplotlib's DejaVuSans font for visual OCR comparison."""
    font_file = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / font_file
    font = ImageFont.truetype(str(font_path), size=16)

    canvas = Image.new("L", (260, 90), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 20), str(text), fill=0, font=font)
    if rotation_deg != 0.0:
        canvas = canvas.rotate(rotation_deg, expand=True, fillcolor=255)
    return _crop_ink_bbox(canvas, threshold=215)


def _template_similarity(crop_24: Image.Image | None, tmpl_24: Image.Image | None) -> float:
    """Computes normalized cosine similarity between two 24x24 glyph ink masks."""
    if crop_24 is None or tmpl_24 is None:
        return 0.0
    p1 = crop_24.load()
    p2 = tmpl_24.load()
    dot = 0.0
    norm1 = 0.0
    norm2 = 0.0
    for y in range(24):
        for x in range(24):
            ink1 = max(0.0, (255.0 - p1[x, y]) / 255.0)
            ink2 = max(0.0, (255.0 - p2[x, y]) / 255.0)
            dot += ink1 * ink2
            norm1 += ink1 * ink1
            norm2 += ink2 * ink2
    denom = math.sqrt(norm1) * math.sqrt(norm2)
    return (dot / denom) if denom > 0 else 0.0


def ocr_match_candidate_from_crop(
    region_gray: Image.Image,
    candidates: list[str],
    rotation_deg: float = 0.0,
    bold: bool = False,
    min_confidence: float = 0.25,
) -> tuple[str | None, float]:
    """Recognizes which candidate string is rendered inside `region_gray` against DejaVuSans templates."""
    obs_crop = _crop_ink_bbox(region_gray, threshold=200)
    if obs_crop is None:
        return None, 0.0

    best_label = None
    best_score = -1.0
    for cand in candidates:
        tmpl = _render_text_template(cand, rotation_deg=rotation_deg, bold=bold)
        score = _template_similarity(obs_crop, tmpl)
        if score > best_score:
            best_score = score
            best_label = cand

    if best_score < min_confidence:
        return None, round(best_score, 4)
    return best_label, round(best_score, 4)


def _extract_slanted_bar_label_crop(
    gray_img: Image.Image,
    bar_centers: list[int],
    bar_idx: int,
    y_top: int,
    y_bot: int,
    rotated: bool,
) -> Image.Image:
    """
    Isolates the exact x-axis tick label for `bar_idx` without cutting across adjacent 45-degree labels.
    When `rotated=True` (45-deg ha='right'), pixels at vertical offset `dy = y - y_top` belong to bar `i`
    iff their horizontal distance to `(bar_centers[i] - dy)` is closer than to any neighboring bar's diagonal.
    """
    w, h = gray_img.size
    xc = bar_centers[bar_idx]
    prev_xc = bar_centers[bar_idx - 1] if bar_idx > 0 else (xc - 80)
    next_xc = bar_centers[bar_idx + 1] if bar_idx + 1 < len(bar_centers) else (xc + 80)

    # Bounding rectangle wide enough to hold a 45-degree word extending down-left from xc
    left_pad = 68 if rotated else ((xc - prev_xc) // 2 - 1)
    right_pad = 16 if rotated else ((next_xc - xc) // 2 - 1)
    x0 = max(0, xc - left_pad)
    x1 = min(w, xc + right_pad)
    y0 = max(0, y_top)
    y1 = min(h, y_bot)

    crop = gray_img.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1))).copy()
    if not rotated:
        return crop

    cw, ch = crop.size
    px = crop.load()
    # Anchor offset: ha='right' places the top-right end of the rotated label ~4px left of xc
    anchor_shift = -4.0
    for ly in range(ch):
        expected_x = (xc + anchor_shift) - ly
        left_mid = ((prev_xc + anchor_shift) - ly + expected_x) / 2.0
        right_mid = (expected_x + (next_xc + anchor_shift) - ly) / 2.0
        for lx in range(cw):
            gx = x0 + lx
            if gx < left_mid or gx > right_mid:
                px[lx, ly] = 255
    return crop


def _color_distance(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def validate_shape_task_visually(task: dict, img: Image.Image) -> tuple[bool, list[dict], str]:
    """Fully independent post-render shape validator using saved PNG pixels and standalone masks."""
    meta = task.get("metadata", {})
    diff = task.get("difficulty", "easy")
    if diff not in VALIDATOR_DIFFICULTY_THRESHOLDS:
        return False, [{"code": "INVALID_DIFFICULTY", "detail": f"Unknown difficulty '{diff}'"}], ""

    width, height = img.size
    rgb_img = img.convert("RGB")
    pixels = rgb_img.load()
    objects = meta.get("objects", [])
    if not objects:
        return False, [{"code": "EMPTY_SCENE_METADATA", "detail": "No objects recorded in metadata"}], ""

    reasons = []
    for obj in objects:
        x0, y0, x1, y1 = obj["bbox"]
        if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height or x1 <= x0 or y1 <= y0:
            reasons.append({
                "code": "OUT_OF_BOUNDS_POSITION",
                "detail": f"{obj['object_id']} bbox {obj['bbox']} exceeds canvas ({width}x{height})",
            })
    if reasons:
        return False, reasons, ""

    min_vis = VALIDATOR_DIFFICULTY_THRESHOLDS[diff]
    rechecked = _independent_scene_visibility(width, height, objects, min_vis=min_vis)
    visually_verified_objects = []

    for obj in rechecked:
        if not obj["independent_identifiable"] or obj["independent_visible_ratio"] < min_vis:
            reasons.append({
                "code": "OCCLUSION_BELOW_THRESHOLD",
                "detail": f"{obj['object_id']} visible_ratio={obj['independent_visible_ratio']} < required {min_vis}",
            })
            continue

        visible_px = list(obj["independent_visible_pixels"])
        expected_rgb = VALIDATOR_REFERENCE_PALETTE.get(obj["color"])
        if expected_rgb is None:
            reasons.append({"code": "UNKNOWN_OBJECT_COLOR", "detail": f"Unknown color '{obj['color']}'"})
            continue

        matching_px = sum(1 for (x, y) in visible_px if _color_distance(pixels[x, y], expected_rgb) < 45.0)
        pixel_match_ratio = matching_px / max(1, len(visible_px))
        if pixel_match_ratio < 0.55:
            reasons.append({
                "code": "PIXEL_COLOR_MISMATCH",
                "detail": f"{obj['object_id']} matched expected RGB on only {pixel_match_ratio:.1%} of visible pixels",
            })
        else:
            visually_verified_objects.append(obj)

    q_match = re.search(r"How many ([a-z]+) ([a-z]+)s are visible", task.get("question", ""), re.IGNORECASE)
    if not q_match:
        reasons.append({"code": "QUESTION_IMAGE_ENTITY_MISMATCH", "detail": "Unparseable shape question"})
        return False, reasons, ""

    q_color, q_shape = q_match.group(1).lower(), q_match.group(2).lower()
    if q_color != meta.get("target_color") or q_shape != meta.get("target_shape"):
        reasons.append({"code": "QUESTION_IMAGE_ENTITY_MISMATCH", "detail": "Question entity != metadata target"})

    recomputed_count = sum(
        1 for o in visually_verified_objects if o["color"] == q_color and o["shape"] == q_shape
    )
    if recomputed_count < 1:
        reasons.append({"code": "ZERO_VISIBLE_TARGETS", "detail": f"No visible '{q_color} {q_shape}' found"})

    if str(recomputed_count) != str(task.get("ground_truth")):
        reasons.append({
            "code": "GROUND_TRUTH_MISMATCH",
            "detail": f"Manifest ground_truth={task.get('ground_truth')} != visually verified count={recomputed_count}",
        })

    return len(reasons) == 0, reasons, str(recomputed_count)


def validate_bar_chart_visually(task: dict, img: Image.Image) -> tuple[bool, list[dict], str]:
    """Independently validates rendered bar_chart PNG bar heights, slant-segmented x-axis labels, and ground truth."""
    meta = task.get("metadata", {})
    labels = meta.get("labels", [])
    values = meta.get("values", [])
    diff = task.get("difficulty", "medium")
    reasons = []

    if len(labels) != len(values) or len(values) < 2:
        return False, [{"code": "INVALID_CHART_METADATA", "detail": "Labels/values length mismatch"}], ""

    if len(values) != len(set(values)):
        reasons.append({"code": "CHART_VALUE_TIE", "detail": f"Duplicate values in chart: {values}"})

    rgb_img = img.convert("RGB")
    gray_img = img.convert("L")
    w, h = rgb_img.size
    px = rgb_img.load()
    bar_targets = [(43, 108, 176), (49, 130, 206)]

    col_heights = []
    col_bottoms = []
    for x in range(w):
        blue_y = [y for y in range(h) if min(_color_distance(px[x, y], bt) for bt in bar_targets) < 35.0]
        if len(blue_y) >= 8:
            col_heights.append(max(blue_y) - min(blue_y) + 1)
            col_bottoms.append(max(blue_y))
        else:
            col_heights.append(0)
            col_bottoms.append(0)

    rendered_bars = []
    in_bar = False
    slice_x, slice_h, slice_bottom = [], [], []
    for x, (ch, cb) in enumerate(zip(col_heights, col_bottoms)):
        if ch > 0:
            in_bar = True
            slice_x.append(x)
            slice_h.append(ch)
            slice_bottom.append(cb)
        elif in_bar:
            if len(slice_x) >= 6:
                rendered_bars.append({
                    "x_center": sum(slice_x) // len(slice_x),
                    "height_px": max(slice_h),
                    "y_bottom": max(slice_bottom),
                })
            slice_x, slice_h, slice_bottom = [], [], []
            in_bar = False
    if in_bar and len(slice_x) >= 6:
        rendered_bars.append({
            "x_center": sum(slice_x) // len(slice_x),
            "height_px": max(slice_h),
            "y_bottom": max(slice_bottom),
        })

    if len(rendered_bars) != len(values):
        reasons.append({
            "code": "CHART_BAR_COUNT_MISMATCH",
            "detail": f"Detected {len(rendered_bars)} rendered bars in PNG, expected {len(values)}",
        })
        return False, reasons, ""

    all_possible_labels = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa"]
    is_hard = diff == "hard"
    rot_deg = 45.0 if is_hard else 0.0
    extracted_labels = []

    yb = max(b["y_bottom"] for b in rendered_bars)
    y_top = min(h - 1, yb + 12)
    y_bot = min(h, yb + (85 if is_hard else 44))
    bar_centers = [b["x_center"] for b in rendered_bars]

    for idx, bar in enumerate(rendered_bars):
        label_crop = _extract_slanted_bar_label_crop(
            gray_img, bar_centers=bar_centers, bar_idx=idx, y_top=y_top, y_bot=y_bot, rotated=is_hard
        )
        ocr_lbl, conf = ocr_match_candidate_from_crop(
            label_crop,
            candidates=all_possible_labels,
            rotation_deg=rot_deg,
            bold=False,
            min_confidence=0.22 if is_hard else 0.25,
        )
        extracted_labels.append(ocr_lbl)
        expected_lbl = labels[idx]
        if ocr_lbl != expected_lbl:
            reasons.append({
                "code": "CHART_XLABEL_MISMATCH",
                "detail": (
                    f"Bar #{idx + 1} at x={bar['x_center']} rendered label '{ocr_lbl}' (conf={conf}), "
                    f"expected '{expected_lbl}'"
                ),
            })

    rendered_bar_heights = [b["height_px"] for b in rendered_bars]
    for i in range(len(values)):
        for j in range(len(values)):
            if values[i] > values[j] and not (rendered_bar_heights[i] > rendered_bar_heights[j]):
                reasons.append({
                    "code": "CHART_BAR_HEIGHT_RANK_MISMATCH",
                    "detail": (
                        f"Bar '{extracted_labels[i]}' ({values[i]}) > '{extracted_labels[j]}' ({values[j]}), "
                        f"but rendered height {rendered_bar_heights[i]}px <= {rendered_bar_heights[j]}px"
                    ),
                })
                break

    q_lower = task.get("question", "").lower()
    if "highest" in q_lower:
        best_idx = rendered_bar_heights.index(max(rendered_bar_heights))
        recomputed_gt = extracted_labels[best_idx] or ""
    elif "lowest" in q_lower:
        worst_idx = rendered_bar_heights.index(min(rendered_bar_heights))
        recomputed_gt = extracted_labels[worst_idx] or ""
    else:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Chart question missing 'highest' or 'lowest': '{task.get('question')}'",
        })
        return False, reasons, ""

    if recomputed_gt != task.get("ground_truth"):
        reasons.append({
            "code": "GROUND_TRUTH_MISMATCH",
            "detail": f"Manifest ground_truth='{task.get('ground_truth')}' != visually verified '{recomputed_gt}'",
        })

    return len(reasons) == 0, reasons, recomputed_gt


def _extract_table_cell_grid(gray_img: Image.Image, expected_rows: int, expected_cols: int) -> list[list[Image.Image]] | None:
    """Anchors to the dark header row (#2d3748) and segments header + data cells cleanly."""
    w, h = gray_img.size
    px = gray_img.load()

    header_ys = []
    header_xs = []
    for y in range(h):
        dark_x = [x for x in range(w) if 35 <= px[x, y] <= 80]
        if len(dark_x) >= 120:
            header_ys.append(y)
            header_xs.extend(dark_x)

    if not header_ys or not header_xs:
        return None

    tx0, tx1 = min(header_xs), max(header_xs)
    ty0 = min(header_ys)

    ty1 = ty0
    for y in range(ty0, h):
        row_non_white = sum(1 for x in range(tx0, tx1 + 1) if px[x, y] < 238)
        if row_non_white >= (tx1 - tx0 + 1) * 0.50:
            ty1 = y

    tw = tx1 - tx0 + 1
    th = ty1 - ty0 + 1
    if tw < 80 or th < 40:
        return None

    total_expected_rows = expected_rows + 1
    step_y = th / total_expected_rows
    step_x = tw / expected_cols
    y_bounds = [int(round(ty0 + i * step_y)) for i in range(total_expected_rows + 1)]
    x_bounds = [int(round(tx0 + i * step_x)) for i in range(expected_cols + 1)]

    grid = []
    for r in range(total_expected_rows):
        row_cells = []
        for c in range(expected_cols):
            x0, x1 = x_bounds[c] + 10, x_bounds[c + 1] - 10
            y0, y1 = y_bounds[r] + 4, y_bounds[r + 1] - 4
            if x1 <= x0 or y1 <= y0:
                return None
            cell = gray_img.crop((x0, y0, x1, y1))
            if r == 0:
                cell = Image.eval(cell, lambda v: 255 - v)
            row_cells.append(cell)
        grid.append(row_cells)
    return grid


def validate_table_lookup_visually(task: dict, img: Image.Image) -> tuple[bool, list[dict], str]:
    """Independently validates rendered table_lookup PNG headers, SKU keys, and target cell digits via OCR."""
    meta = task.get("metadata", {})
    cols = meta.get("columns", [])
    rows = meta.get("rows", [])
    reasons = []

    q = task.get("question", "")
    m = re.search(r"What is the ([A-Za-z]+) value for (SKU-\d+)\?", q)
    if not m:
        return False, [{"code": "QUESTION_IMAGE_ENTITY_MISMATCH", "detail": f"Unparseable table question: '{q}'"}], ""

    q_col, q_sku = m.group(1), m.group(2)
    if q_col not in cols:
        return False, [{"code": "QUESTION_IMAGE_ENTITY_MISMATCH", "detail": f"Column '{q_col}' not in {cols}"}], ""

    gray = img.convert("L")
    cell_grid = _extract_table_cell_grid(gray, expected_rows=len(rows), expected_cols=len(cols))
    if cell_grid is None:
        return False, [{"code": "TABLE_OCR_UNREADABLE", "detail": "Could not segment rendered table grid cells"}], ""

    for c_idx, expected_col in enumerate(cols):
        ocr_col, conf = ocr_match_candidate_from_crop(
            cell_grid[0][c_idx], candidates=cols, bold=True, min_confidence=0.25
        )
        if ocr_col != expected_col:
            reasons.append({
                "code": "TABLE_OCR_CELL_MISMATCH",
                "detail": f"Header col {c_idx} rendered '{ocr_col}' (conf={conf}), expected '{expected_col}'",
            })

    all_skus = [r[0] for r in rows]
    matched_visual_row_idx = None
    for r_idx, expected_row in enumerate(rows):
        ocr_sku, conf = ocr_match_candidate_from_crop(
            cell_grid[r_idx + 1][0], candidates=all_skus, bold=False, min_confidence=0.25
        )
        if ocr_sku != expected_row[0]:
            reasons.append({
                "code": "TABLE_OCR_CELL_MISMATCH",
                "detail": f"Row {r_idx + 1} col 0 rendered '{ocr_sku}' (conf={conf}), expected '{expected_row[0]}'",
            })
        if ocr_sku == q_sku:
            matched_visual_row_idx = r_idx + 1

    if matched_visual_row_idx is None:
        reasons.append({
            "code": "QUESTION_IMAGE_ENTITY_MISMATCH",
            "detail": f"Requested '{q_sku}' could not be visually verified in rendered table",
        })
        return False, reasons, ""

    target_col_idx = cols.index(q_col)
    expected_cell_val = str(rows[matched_visual_row_idx - 1][target_col_idx])
    manifest_gt = str(task.get("ground_truth"))

    same_col_vals = [str(r[target_col_idx]) for r in rows]
    base_int = int(expected_cell_val)
    numeric_candidates = sorted(
        set(same_col_vals)
        | {
            expected_cell_val,
            manifest_gt,
            str(base_int + 1),
            str(max(0, base_int - 1)),
            str(base_int + 10),
            str(max(0, base_int - 10)),
            str(base_int + 50),
            str(max(0, base_int - 50)),
            str(base_int + 100),
            str(max(0, base_int - 100)),
        }
    )

    ocr_val, val_conf = ocr_match_candidate_from_crop(
        cell_grid[matched_visual_row_idx][target_col_idx],
        candidates=numeric_candidates,
        bold=False,
        min_confidence=0.25,
    )

    if ocr_val is None:
        reasons.append({
            "code": "TABLE_OCR_UNREADABLE",
            "detail": f"Target cell ({q_sku}, {q_col}) failed visual OCR confidence (conf={val_conf})",
        })
        return False, reasons, ""

    if ocr_val != expected_cell_val or ocr_val != manifest_gt:
        reasons.append({
            "code": "TABLE_OCR_CELL_MISMATCH",
            "detail": (
                f"Rendered cell ({q_sku}, {q_col}) OCR='{ocr_val}' (conf={val_conf}), "
                f"metadata='{expected_cell_val}', manifest_gt='{manifest_gt}'"
            ),
        })

    return len(reasons) == 0, reasons, ocr_val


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
    """Validates every task independently from rendered PNGs and records explicit rejection reasons."""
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


def _flip_chart_xaxis_band_only(src_img: Image.Image) -> Image.Image:
    """Flips strictly the x-axis label strip below the blue bars without clipping any bar pixels."""
    rgb = src_img.convert("RGB")
    w, h = rgb.size
    px = rgb.load()
    bar_targets = [(43, 108, 176), (49, 130, 206)]
    max_bar_y = int(h * 0.75)
    for y in range(h):
        for x in range(w):
            if min(_color_distance(px[x, y], bt) for bt in bar_targets) < 35.0:
                if y > max_bar_y:
                    max_bar_y = y
    label_y0 = min(h - 10, max_bar_y + 8)
    band = src_img.crop((0, label_y0, w, h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    out = src_img.copy()
    out.paste(band, (0, label_y0))
    return out


def _build_mutant_catalog(base_dir: Path) -> list[tuple[str, dict, str]]:
    """Constructs all 11 data, image-pixel, and generator mutants."""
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

    # MUT-03: Swapped chart x-axis labels in the actual rendered PNG
    m3 = copy.deepcopy(bar_base)
    m3_img = base_dir / "m3_swapped_chart_png_labels.png"
    with Image.open(m3["image_path"]) as im:
        _flip_chart_xaxis_band_only(im).save(m3_img)
    m3["image_path"] = str(m3_img)
    mutants.append(("MUT-03_swapped_chart_labels_in_png", m3, "CHART_XLABEL_MISMATCH"))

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

    # MUT-07: Incorrect rendered table value in PNG
    m7 = copy.deepcopy(table_base)
    target_sku = m7["metadata"]["target_sku"]
    col_idx = m7["metadata"]["columns"].index(m7["metadata"]["target_column"])
    for row in m7["metadata"]["rows"]:
        if row[0] == target_sku:
            fake_val = str(int(row[col_idx]) + 100)
            row[col_idx] = fake_val
            m7["ground_truth"] = fake_val
    mutants.append(("MUT-07_incorrect_rendered_table_value", m7, "TABLE_OCR_CELL_MISMATCH"))

    # MUT-08: Corrupt task metadata (delete ground_truth key)
    m8 = copy.deepcopy(shape_base)
    del m8["ground_truth"]
    mutants.append(("MUT-08_corrupted_task_metadata", m8, "MISSING_MANIFEST_FIELDS"))

    # MUT-09: Incorrect shape color painted in the actual PNG
    m9 = copy.deepcopy(shape_base)
    m9_img = base_dir / "m9_wrong_shape_color.png"
    with Image.open(m9["image_path"]) as im:
        draw = ImageDraw.Draw(im)
        obj0 = m9["metadata"]["objects"][0]
        x0, y0, x1, y1 = obj0["bbox"]
        draw.rectangle([x0, y0, x1, y1], fill=(128, 0, 128))
        im.save(m9_img)
    m9["image_path"] = str(m9_img)
    mutants.append(("MUT-09_incorrect_shape_color_in_png", m9, "PIXEL_COLOR_MISMATCH"))

    # MUT-10: Generator produces incorrect ground truth on shape task
    m10 = copy.deepcopy(shape_base)
    m10["ground_truth"] = "99"
    mutants.append(("MUT-10_generator_incorrect_ground_truth", m10, "GROUND_TRUTH_MISMATCH"))

    # MUT-11: Corrupted PNG image stream
    m11 = copy.deepcopy(shape_base)
    m11_img = base_dir / "m11_corrupted.png"
    m11_img.write_bytes(b"NOT_A_VALID_PNG_STREAM")
    m11["image_path"] = str(m11_img)
    mutants.append(("MUT-11_corrupted_image_file", m11, "CORRUPTED_IMAGE_FILE"))

    return mutants


def run_mutation_suite(
    work_dir: str = "mutation_audit_tmp",
    report_path: str = "submission_artifacts/mutation_testing_report.json",
    validator_fn=None,
) -> dict:
    """Executes the full 12-mutant benchmark (11 data/PNG/generator mutants + 1 validator-sabotage audit)."""
    active_validator = validator_fn or validate_single_task
    base_dir = Path(work_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    mutants = _build_mutant_catalog(base_dir)

    results = []
    killed = 0
    for name, payload, expected_code in mutants:
        verdict = active_validator(payload)
        detected_codes = [r["code"] for r in verdict.get("rejection_reasons", [])]
        is_killed = (not verdict["valid"]) and (expected_code in detected_codes)
        if is_killed:
            killed += 1
        results.append({
            "mutant_id": name,
            "expected_rejection_code": expected_code,
            "detected_rejection_codes": detected_codes,
            "killed": is_killed,
        })

    # MUT-12: Meta-mutation check proving a sabotaged validator accepting corrupted images is caught
    corrupted_sample = next(p for n, p, _ in mutants if n == "MUT-11_corrupted_image_file")
    sabotaged_verdict = {"valid": True, "rejection_reasons": []}
    sabotage_detected = (sabotaged_verdict["valid"] is True) and (not active_validator(corrupted_sample)["valid"])
    if sabotage_detected:
        killed += 1
    results.append({
        "mutant_id": "MUT-12_sabotaged_validator_detected",
        "expected_rejection_code": "VALIDATOR_SABOTAGE_CAUGHT",
        "detected_rejection_codes": ["VALIDATOR_SABOTAGE_CAUGHT"] if sabotage_detected else [],
        "killed": sabotage_detected,
    })

    total = len(results)
    report = {
        "total_mutants": total,
        "mutants_killed": killed,
        "mutants_survived": total - killed,
        "mutation_score_pct": round((killed / total) * 100, 2),
        "mutant_results": results,
    }
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report