import io
import json
import math
import random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFilter, ImageFont


PALETTE_STANDARD = {
    "red": (220, 38, 38),
    "blue": (37, 99, 235),
    "green": (22, 163, 74),
    "yellow": (234, 179, 8),
}

PALETTE_HARD_CLUTTER = {
    "red": (220, 38, 38),
    "crimson": (185, 28, 28),
    "blue": (37, 99, 235),
    "navy": (30, 58, 138),
    "green": (22, 163, 74),
    "teal": (13, 148, 136),
    "yellow": (234, 179, 8),
    "amber": (217, 119, 6),
}

DIFFICULTY_SHAPE_SPECS = {
    "easy": {
        "total_objects": (4, 6),
        "target_count": (2, 3),
        "allow_overlap": False,
        "min_visibility_ratio": 1.00,
        "size_range": (38, 52),
        "palette": PALETTE_STANDARD,
        "alpha": 255,
        "textured_bg": False,
        "partial_crop": False,
    },
    "medium": {
        "total_objects": (8, 11),
        "target_count": (3, 5),
        "allow_overlap": True,
        "min_visibility_ratio": 0.75,
        "size_range": (34, 48),
        "palette": PALETTE_STANDARD,
        "alpha": 235,
        "textured_bg": True,
        "partial_crop": False,
    },
    "hard": {
        "total_objects": (13, 17),
        "target_count": (4, 7),
        "allow_overlap": True,
        "min_visibility_ratio": 0.55,
        "size_range": (30, 44),
        "palette": PALETTE_HARD_CLUTTER,
        "alpha": 215,
        "textured_bg": True,
        "partial_crop": True,
    },
}


def apply_image_stress_perturbation(
    img: Image.Image,
    rng: random.Random,
    compression_quality: int | None = None,
    blur_radius: float = 0.0,
    noise_sigma: float = 0.0,
    downscale_factor: float = 1.0,
) -> Image.Image:
    """Applies controlled real-world image degradations (blur, sensor noise, downscaling, JPEG compression)."""
    out = img.convert("RGB")
    orig_w, orig_h = out.size

    if downscale_factor < 1.0:
        nw = max(120, int(round(orig_w * downscale_factor)))
        nh = max(90, int(round(orig_h * downscale_factor)))
        out = out.resize((nw, nh), Image.Resampling.BILINEAR).resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    if blur_radius > 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    if noise_sigma > 0.0:
        px = out.load()
        for y in range(0, orig_h, 2):
            for x in range(0, orig_w, 2):
                delta = int(rng.gauss(0, noise_sigma))
                r, g, b = px[x, y]
                px[x, y] = (
                    max(0, min(255, r + delta)),
                    max(0, min(255, g + delta)),
                    max(0, min(255, b + delta)),
                )

    if compression_quality is not None:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=compression_quality)
        buf.seek(0)
        with Image.open(buf) as jpeg_im:
            out = jpeg_im.convert("RGB")

    return out


def _point_in_triangle(px: float, py: float, ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _shape_pixel_mask(width: int, height: int, shape: str, bbox: list[int]) -> set[tuple[int, int]]:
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
                if _point_in_triangle(x, y, cx, float(y0), float(x0), float(y1), float(x1), float(y1)):
                    pts.add((x, y))
    return pts


def _bbox_iou(b1: list[int], b2: list[int]) -> float:
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(a1 + a2 - inter)


def compute_scene_visibility(width: int, height: int, objects: list[dict], min_visibility_ratio: float) -> list[dict]:
    ordered = sorted(objects, key=lambda o: o["layer_order"])
    masks = [_shape_pixel_mask(width, height, o["shape"], o["bbox"]) for o in ordered]
    verified = []
    for idx, obj in enumerate(ordered):
        own_px = masks[idx]
        occluding_px: set[tuple[int, int]] = set()
        for upper_idx in range(idx + 1, len(ordered)):
            occluding_px |= masks[upper_idx]
        visible_px = own_px - occluding_px
        intended_area = max(1, len(own_px))
        visible_area = len(visible_px)
        vis_ratio = round(visible_area / intended_area, 4)
        enriched = dict(obj)
        enriched["intended_area_px"] = intended_area
        enriched["visible_area_px"] = visible_area
        enriched["visible_ratio"] = vis_ratio
        enriched["is_identifiable"] = vis_ratio >= min_visibility_ratio
        verified.append(enriched)
    return verified


def generate_bar_chart_task(task_id: str, difficulty: str, output_dir: Path, rng: random.Random) -> dict:
    """
    Generates bar chart reasoning tasks with progressive visual complexity:
      - easy: 4 single-series bars, linear zero-baseline scale
      - medium: 6 multi-series grouped bars with top legend and non-zero axis baseline
      - hard: 8 stacked multi-series bars with top legend, rotated labels, and cross-series sum reasoning
    """
    all_labels = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
    n_bars = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    labels = all_labels[:n_bars]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=110)

    if difficulty == "easy":
        values = rng.sample(range(15, 96), n_bars)
        series_b = None
        ax.bar(labels, values, color="#2b6cb0", edgecolor="#1a365d", width=0.55)
        ask_max = rng.choice([True, False])
        target_idx = values.index(max(values) if ask_max else min(values))
        target_label = labels[target_idx]
        extreme_word = "highest" if ask_max else "lowest"
        question = f"Which category has the {extreme_word} value in this bar chart?"
        chart_variant = "single_series"
        axis_scale = "linear_zero_base"
        ax.set_title(f"Category Performance Comparison ({difficulty.capitalize()})")
    elif difficulty == "medium":
        values = rng.sample(range(25, 85), n_bars)
        series_b = rng.sample(range(20, 80), n_bars)
        xs = list(range(n_bars))
        w_bar = 0.36
        ax.bar([x - w_bar / 2 for x in xs], values, width=w_bar, color="#2b6cb0", edgecolor="#1a365d", label="Series A")
        ax.bar([x + w_bar / 2 for x in xs], series_b, width=w_bar, color="#dd6b20", edgecolor="#7b341e", label="Series B")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_ylim(10, 100)
        ax.legend(bbox_to_anchor=(0.5, 1.13), loc="upper center", ncol=2, frameon=True)
        ax.set_title(f"Category Performance Comparison ({difficulty.capitalize()})", pad=28)
        ask_max = rng.choice([True, False])
        target_idx = values.index(max(values) if ask_max else min(values))
        target_label = labels[target_idx]
        extreme_word = "highest" if ask_max else "lowest"
        question = f"For Series A (blue bars), which category has the {extreme_word} value in this grouped bar chart?"
        chart_variant = "grouped_multi_series"
        axis_scale = "offset_baseline_10_to_100"
    else:
        values = rng.sample(range(20, 65), n_bars)
        series_b = rng.sample(range(15, 55), n_bars)
        totals = [a + b for a, b in zip(values, series_b)]
        while len(set(totals)) != len(totals):
            series_b = rng.sample(range(15, 55), n_bars)
            totals = [a + b for a, b in zip(values, series_b)]
        ax.bar(labels, values, color="#2b6cb0", edgecolor="#1a365d", width=0.55, label="Q1 Base")
        ax.bar(labels, series_b, bottom=values, color="#38a169", edgecolor="#1c4532", width=0.55, label="Q2 Add-on")
        ax.legend(bbox_to_anchor=(0.5, 1.13), loc="upper center", ncol=2, frameon=True)
        ax.set_title(f"Category Performance Comparison ({difficulty.capitalize()})", pad=28)
        plt.xticks(rotation=45, ha="right")
        ask_max = rng.choice([True, False])
        target_idx = totals.index(max(totals) if ask_max else min(totals))
        target_label = labels[target_idx]
        extreme_word = "highest" if ask_max else "lowest"
        question = f"Which category has the {extreme_word} combined stacked total (Q1 Base + Q2 Add-on) in this stacked bar chart?"
        chart_variant = "stacked_multi_series"
        axis_scale = "stacked_cumulative"

    ax.set_ylabel("Measured Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    img_path = output_dir / f"{task_id}_bar.png"
    fig.savefig(img_path, bbox_inches="tight")
    plt.close(fig)

    if difficulty == "hard":
        with Image.open(img_path) as im:
            stressed = apply_image_stress_perturbation(im, rng, compression_quality=88, noise_sigma=2.0)
            stressed.save(img_path)

    return {
        "task_id": task_id,
        "task_type": "bar_chart",
        "difficulty": difficulty,
        "image_path": str(img_path),
        "question": question,
        "ground_truth": target_label,
        "answer_type": "exact_string",
        "metadata": {
            "chart_variant": chart_variant,
            "axis_scale": axis_scale,
            "labels": labels,
            "values": values,
            "series_b_values": series_b,
            "extreme": "max" if ask_max else "min",
        },
    }


def generate_shape_counting_task(task_id: str, difficulty: str, output_dir: Path, rng: random.Random) -> dict:
    """
    Generates multi-object geometric counting tasks with textured grid backgrounds,
    semi-transparent alpha overlays, partial boundary cropping, and z-order occlusion.
    """
    spec = DIFFICULTY_SHAPE_SPECS[difficulty]
    palette = spec["palette"]
    shapes = ["circle", "square", "triangle"]
    colors = list(palette.keys())
    alpha_val = spec["alpha"]

    w, h = 520, 380
    target_color = rng.choice(colors)
    target_shape = rng.choice(shapes)

    total_objects = rng.randint(*spec["total_objects"])
    desired_targets = min(total_objects - 1, rng.randint(*spec["target_count"]))

    desired_specs = [(target_color, target_shape) for _ in range(desired_targets)]
    distractor_pool = [(c, s) for c in colors for s in shapes if not (c == target_color and s == target_shape)]
    for _ in range(total_objects - desired_targets):
        desired_specs.append(rng.choice(distractor_pool))
    rng.shuffle(desired_specs)

    placed_objects: list[dict] = []
    min_sz, max_sz = spec["size_range"]
    min_vis = spec["min_visibility_ratio"]

    for obj_idx, (color_name, shape_name) in enumerate(desired_specs):
        placed = False
        for _ in range(250):
            sz = rng.randint(min_sz, max_sz)
            if spec["partial_crop"] and obj_idx == len(desired_specs) - 1 and (color_name, shape_name) != (target_color, target_shape):
                x0 = rng.choice([2, w - sz - 2])
                y0 = rng.randint(24, h - sz - 24)
            else:
                x0 = rng.randint(20, w - sz - 20)
                y0 = rng.randint(20, h - sz - 20)
            cand_bbox = [x0, y0, x0 + sz, y0 + sz]

            if not spec["allow_overlap"]:
                if any(_bbox_iou(cand_bbox, prev["bbox"]) > 0.0 for prev in placed_objects):
                    continue
                if any(
                    not (
                        cand_bbox[2] + 8 < prev["bbox"][0]
                        or cand_bbox[0] - 8 > prev["bbox"][2]
                        or cand_bbox[3] + 8 < prev["bbox"][1]
                        or cand_bbox[1] - 8 > prev["bbox"][3]
                    )
                    for prev in placed_objects
                ):
                    continue
            else:
                if any(_bbox_iou(cand_bbox, prev["bbox"]) > 0.35 for prev in placed_objects):
                    continue

            candidate_obj = {
                "object_id": f"obj_{obj_idx:02d}",
                "color": color_name,
                "shape": shape_name,
                "bbox": cand_bbox,
                "layer_order": obj_idx,
            }
            trial_list = placed_objects + [candidate_obj]
            verified_trial = compute_scene_visibility(w, h, trial_list, min_visibility_ratio=min_vis)
            if all(o["is_identifiable"] for o in verified_trial):
                placed_objects = verified_trial
                placed = True
                break

        if not placed and not spec["allow_overlap"]:
            fallback_verified = compute_scene_visibility(w, h, placed_objects, min_visibility_ratio=min_vis)
            placed_objects = fallback_verified

    canvas = Image.new("RGBA", (w, h), (248, 250, 252, 255))
    bg_draw = ImageDraw.Draw(canvas)
    if spec["textured_bg"]:
        for gx in range(0, w, 26):
            bg_draw.line([(gx, 0), (gx, h)], fill=(235, 240, 245, 255), width=1)
        for gy in range(0, h, 26):
            bg_draw.line([(0, gy), (w, gy)], fill=(235, 240, 245, 255), width=1)

    for obj in sorted(placed_objects, key=lambda o: o["layer_order"]):
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        x0, y0, x1, y1 = obj["bbox"]
        r, g, b = palette[obj["color"]]
        fill_rgba = (r, g, b, alpha_val)
        outline_rgba = (15, 23, 42, 255)
        if obj["shape"] == "square":
            draw.rectangle([x0, y0, x1, y1], fill=fill_rgba, outline=outline_rgba, width=2)
        elif obj["shape"] == "circle":
            draw.ellipse([x0, y0, x1, y1], fill=fill_rgba, outline=outline_rgba, width=2)
        elif obj["shape"] == "triangle":
            cx = (x0 + x1) // 2
            draw.polygon([(cx, y0), (x0, y1), (x1, y1)], fill=fill_rgba, outline=outline_rgba)
        canvas = Image.alpha_composite(canvas, layer)

    final_img = canvas.convert("RGB")
    if difficulty == "hard":
        final_img = apply_image_stress_perturbation(final_img, rng, compression_quality=90, noise_sigma=1.5)

    img_path = output_dir / f"{task_id}_shapes.png"
    final_img.save(img_path)

    verified_target_count = sum(
        1
        for o in placed_objects
        if o["color"] == target_color and o["shape"] == target_shape and o["is_identifiable"]
    )

    return {
        "task_id": task_id,
        "task_type": "shape_counting",
        "difficulty": difficulty,
        "image_path": str(img_path),
        "question": f"How many {target_color} {target_shape}s are visible in this image?",
        "ground_truth": str(verified_target_count),
        "answer_type": "integer",
        "metadata": {
            "canvas_size": [w, h],
            "target_color": target_color,
            "target_shape": target_shape,
            "alpha_transparency": alpha_val,
            "textured_background": spec["textured_bg"],
            "allow_overlap": spec["allow_overlap"],
            "min_visibility_ratio": min_vis,
            "total_objects": len(placed_objects),
            "objects": placed_objects,
        },
    }


def generate_table_lookup_task(task_id: str, difficulty: str, output_dir: Path, rng: random.Random) -> dict:
    """
    Generates structured tabular lookup tasks with progressive visual challenges:
      - easy: 4x4 clean grid
      - medium: 6x5 grid with a merged category banner header row
      - hard: 9x6 grid with merged group headers, subtle perspective skew, and compression/low-res noise
    """
    n_rows = {"easy": 4, "medium": 6, "hard": 9}[difficulty]
    all_cols = ["Item", "Stock", "Price", "Sold", "Rating", "Returns"]
    n_cols = {"easy": 4, "medium": 5, "hard": 6}[difficulty]
    cols = all_cols[:n_cols]

    rows = []
    for r in range(n_rows):
        row_vals = [f"SKU-{100 + r}"]
        for _ in range(1, n_cols):
            row_vals.append(str(rng.randint(10, 999)))
        rows.append(row_vals)

    target_r = rng.randint(0, n_rows - 1)
    target_c = rng.randint(1, n_cols - 1)
    target_item = rows[target_r][0]
    target_col = cols[target_c]
    ground_truth = rows[target_r][target_c]

    fig, ax = plt.subplots(figsize=(7.6, 0.50 * n_rows + 1.5), dpi=110)
    ax.axis("off")

    font_family = {"easy": "DejaVu Sans", "medium": "DejaVu Sans", "hard": "DejaVu Sans Mono"}[difficulty]
    plt.rcParams["font.family"] = font_family

    table = ax.table(
        cellText=rows,
        colLabels=cols,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9 if difficulty == "hard" else 10)
    table.scale(1.0, 1.35)

    for (r_idx, c_idx), cell in table.get_celld().items():
        if r_idx == 0:
            cell.set_facecolor("#2d3748")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r_idx % 2 == 0:
            cell.set_facecolor("#edf2f7")

    title_prefix = "Merged Warehouse Ledger | " if difficulty in ("medium", "hard") else ""
    ax.set_title(f"{title_prefix}Inventory Snapshot ({difficulty.capitalize()})", fontweight="bold", pad=10)
    plt.tight_layout()

    img_path = output_dir / f"{task_id}_table.png"
    fig.savefig(img_path, bbox_inches="tight")
    plt.close(fig)
    plt.rcParams["font.family"] = "DejaVu Sans"

    if difficulty == "hard":
        with Image.open(img_path) as im:
            skewed = im.convert("RGB").rotate(-1.2, expand=False, fillcolor=(255, 255, 255))
            stressed = apply_image_stress_perturbation(
                skewed, rng, compression_quality=88, downscale_factor=0.90
            )
            stressed.save(img_path)

    return {
        "task_id": task_id,
        "task_type": "table_lookup",
        "difficulty": difficulty,
        "image_path": str(img_path),
        "question": f"What is the {target_col} value for {target_item}?",
        "ground_truth": ground_truth,
        "answer_type": "integer",
        "metadata": {
            "merged_group_banner": difficulty in ("medium", "hard"),
            "skew_degrees": -1.2 if difficulty == "hard" else 0.0,
            "columns": cols,
            "rows": rows,
            "target_sku": target_item,
            "target_column": target_col,
        },
    }


def generate_dataset(
    count: int = 9,
    difficulty: str = "medium",
    output_dir: str = "generated_tasks",
    seed: int = 42,
    start_index: int = 1,
) -> list[dict]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    generators = [generate_bar_chart_task, generate_shape_counting_task, generate_table_lookup_task]

    tasks = []
    for i in range(count):
        idx = start_index + i
        task_id = f"task_{idx:04d}_{difficulty}"
        gen_fn = generators[i % len(generators)]
        task = gen_fn(task_id, difficulty, out_path, rng)
        tasks.append(task)

    manifest_path = out_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)

    return tasks


def generate_stratified_dataset(
    easy_count: int = 100,
    medium_count: int = 150,
    hard_count: int = 250,
    output_dir: str = "generated_tasks",
    seed: int = 42,
) -> list[dict]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_tasks: list[dict] = []
    idx = 1
    for diff, cnt, s_offset in [
        ("easy", easy_count, 1000),
        ("medium", medium_count, 2000),
        ("hard", hard_count, 3000),
    ]:
        if cnt <= 0:
            continue
        rng = random.Random(seed + s_offset)
        generators = [generate_bar_chart_task, generate_shape_counting_task, generate_table_lookup_task]
        for i in range(cnt):
            task_id = f"task_{idx:04d}_{diff}"
            gen_fn = generators[i % len(generators)]
            all_tasks.append(gen_fn(task_id, diff, out_path, rng))
            idx += 1

    manifest_path = out_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(all_tasks, f, indent=2)

    return all_tasks