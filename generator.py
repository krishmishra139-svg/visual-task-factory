import json
import math
import random
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DIFFICULTY_SHAPE_SPECS = {
    "easy": {
        "condition_name": "Level 1 - Clear objects (non-overlapping)",
        "total_shapes_range": (6, 9),
        "radius_range": (24, 34),
        "max_overlap_ratio": 0.0,
        "min_visibility_ratio": 1.0,
        "allow_similar_colors": False,
    },
    "medium": {
        "condition_name": "Level 2 - Moderate complexity (controlled overlap)",
        "total_shapes_range": (11, 15),
        "radius_range": (18, 28),
        "max_overlap_ratio": 0.25,
        "min_visibility_ratio": 0.75,
        "allow_similar_colors": False,
    },
    "hard": {
        "condition_name": "Level 3 - Difficult scenes (partial occlusion & clutter)",
        "total_shapes_range": (16, 22),
        "radius_range": (14, 23),
        "max_overlap_ratio": 0.45,
        "min_visibility_ratio": 0.55,
        "allow_similar_colors": True,
    },
}

PALETTE_STANDARD = {
    "red": (220, 48, 48),
    "blue": (41, 112, 219),
    "green": (40, 167, 69),
    "yellow": (235, 185, 25),
}

PALETTE_HARD_CLUTTER = {
    "red": (220, 48, 48),
    "crimson": (185, 28, 68),
    "blue": (41, 112, 219),
    "navy": (28, 62, 138),
    "green": (40, 167, 69),
    "teal": (24, 148, 138),
}


def _shape_pixel_mask(width: int, height: int, shape: str, bbox: list[int]) -> set[tuple[int, int]]:
    """Returns the exact set of integer (x, y) pixels occupied by a shape inside its bounding box."""
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    rx = max(1.0, (x1 - x0) / 2.0)
    ry = max(1.0, (y1 - y0) / 2.0)
    pixels = set()

    for y in range(max(0, y0), min(height, y1 + 1)):
        for x in range(max(0, x0), min(width, x1 + 1)):
            if shape == "square":
                pixels.add((x, y))
            elif shape == "circle":
                if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0:
                    pixels.add((x, y))
            elif shape == "triangle":
                # Isosceles triangle pointing up inside [x0..x1, y0..y1]
                rel_y = (y - y0) / max(1.0, float(y1 - y0))
                if 0.0 <= rel_y <= 1.0:
                    half_w = rel_y * rx
                    if abs(x - cx) <= half_w:
                        pixels.add((x, y))
    return pixels


def compute_scene_visibility(width: int, height: int, objects: list[dict], min_visibility_ratio: float) -> list[dict]:
    """
    Independently computes exact unoccluded pixel visibility for every object in layer order
    (later objects paint over earlier objects). Updates visibility metadata in-place.
    """
    masks = [_shape_pixel_mask(width, height, obj["shape"], obj["bbox"]) for obj in objects]
    verified = []

    for idx, obj in enumerate(objects):
        own_pixels = masks[idx]
        occluding_pixels = set()
        for upper_idx in range(idx + 1, len(objects)):
            occluding_pixels |= masks[upper_idx]

        visible_pixels = own_pixels - occluding_pixels
        intended_area = len(own_pixels)
        visible_area = len(visible_pixels)
        vis_ratio = round(visible_area / intended_area, 4) if intended_area > 0 else 0.0
        identifiable = vis_ratio >= min_visibility_ratio and visible_area > 0

        updated = dict(obj)
        updated["intended_area_px"] = intended_area
        updated["visible_area_px"] = visible_area
        updated["visible_ratio"] = vis_ratio
        updated["is_identifiable"] = identifiable
        verified.append(updated)

    return verified


def _draw_shape_on_canvas(draw: ImageDraw.ImageDraw, shape: str, bbox: list[int], rgb: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) // 2
    if shape == "circle":
        draw.ellipse([x0, y0, x1, y1], fill=rgb, outline=(25, 25, 25), width=2)
    elif shape == "square":
        draw.rectangle([x0, y0, x1, y1], fill=rgb, outline=(25, 25, 25), width=2)
    elif shape == "triangle":
        draw.polygon([(cx, y0), (x0, y1), (x1, y1)], fill=rgb, outline=(25, 25, 25))


def generate_bar_chart_task(task_id: str, difficulty: str, output_dir: Path, rng: random.Random) -> dict:
    """Generates a bar chart task with strictly unique values (zero tie ambiguity)."""
    n_bars = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    all_labels = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa"]
    labels = rng.sample(all_labels, n_bars)

    if difficulty == "easy":
        values = rng.sample(range(15, 95, 10), n_bars)
    elif difficulty == "medium":
        values = rng.sample(range(20, 95, 4), n_bars)
    else:
        base = rng.randint(45, 75)
        offsets = rng.sample(range(0, n_bars * 2), n_bars)
        values = [base + off for off in offsets]

    assert len(values) == len(set(values)), "Bar chart values must be strictly unique"

    ask_max = rng.choice([True, False])
    if ask_max:
        gt_label = labels[values.index(max(values))]
        question = "Which category has the highest bar value? Answer with only the category name."
    else:
        gt_label = labels[values.index(min(values))]
        question = "Which category has the lowest bar value? Answer with only the category name."

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    colors = ["#2b6cb0" if difficulty == "easy" else "#3182ce" for _ in labels]
    bars = ax.bar(labels, values, color=colors, edgecolor="#1a202c", linewidth=1.0)
    ax.set_ylim(0, max(values) + 15)
    ax.set_ylabel("Metric Score")
    ax.set_title(f"Category Performance ({difficulty.capitalize()})")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    if difficulty == "easy":
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, str(val), ha="center", va="bottom", fontsize=9)
    elif difficulty == "hard":
        plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    img_path = output_dir / f"{task_id}_bar.png"
    fig.savefig(img_path)
    plt.close(fig)

    return {
        "task_id": task_id,
        "task_type": "bar_chart",
        "difficulty": difficulty,
        "image_path": str(img_path).replace("\\", "/"),
        "question": question,
        "ground_truth": gt_label,
        "answer_type": "exact_string",
        "metadata": {
            "labels": labels,
            "values": values,
            "query_mode": "max" if ask_max else "min",
        },
    }


def generate_shape_counting_task(task_id: str, difficulty: str, output_dir: Path, rng: random.Random) -> dict:
    """
    Generates a shape-counting image under three independently validated visibility regimes:
      - easy:   Level 1 - Clear non-overlapping objects (visibility == 1.0)
      - medium: Level 2 - Moderate complexity with controlled overlap (visibility >= 0.75)
      - hard:   Level 3 - Difficult scenes with partial occlusion & clutter (visibility >= 0.55)
    Every object's coordinates, shape, color, layer_order, and verified visible pixel ratio are stored.
    Ground truth is computed strictly from verified identifiable objects in the rendered scene.
    """
    spec = DIFFICULTY_SHAPE_SPECS[difficulty]
    width, height = 520, 380
    margin = 24
    shapes_pool = ["circle", "square", "triangle"]
    palette = PALETTE_HARD_CLUTTER if spec["allow_similar_colors"] else PALETTE_STANDARD
    color_names = list(palette.keys())

    target_count_goal = rng.randint(*spec["total_shapes_range"])
    placed_objects: list[dict] = []

    for obj_idx in range(target_count_goal):
        shape = rng.choice(shapes_pool)
        color_name = rng.choice(color_names)
        radius = rng.randint(*spec["radius_range"])

        for _ in range(120):
            cx = rng.randint(margin + radius, width - margin - radius)
            cy = rng.randint(margin + radius, height - margin - radius)
            bbox = [cx - radius, cy - radius, cx + radius, cy + radius]

            candidate = {
                "object_id": f"obj_{len(placed_objects) + 1:02d}",
                "shape": shape,
                "color": color_name,
                "bbox": bbox,
                "layer_order": len(placed_objects),
            }
            trial_scene = placed_objects + [candidate]
            checked_scene = compute_scene_visibility(
                width, height, trial_scene, min_visibility_ratio=spec["min_visibility_ratio"]
            )

            # Enforce per-object minimum visibility and pairwise overlap cap
            all_identifiable = all(o["is_identifiable"] for o in checked_scene)
            max_occlusion = max(round(1.0 - o["visible_ratio"], 4) for o in checked_scene)
            if all_identifiable and max_occlusion <= spec["max_overlap_ratio"] + 1e-6:
                placed_objects = checked_scene
                break

    # Final independent post-placement verification pass
    verified_objects = compute_scene_visibility(
        width, height, placed_objects, min_visibility_ratio=spec["min_visibility_ratio"]
    )
    assert len(verified_objects) >= 3, "Scene failed minimum object placement count"
    assert all(o["is_identifiable"] for o in verified_objects), "Hidden/unidentifiable object detected"

    # Choose a target (color, shape) that has >= 1 verified identifiable object in the rendered scene
    identifiable_objs = [o for o in verified_objects if o["is_identifiable"]]
    chosen = rng.choice(identifiable_objs)
    target_color = chosen["color"]
    target_shape = chosen["shape"]

    # Ground truth derived strictly from verified identifiable objects in the rendered image
    gt_count = sum(
        1
        for o in identifiable_objs
        if o["color"] == target_color and o["shape"] == target_shape
    )

    canvas = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(203, 213, 225), width=2)

    for obj in verified_objects:
        _draw_shape_on_canvas(draw, obj["shape"], obj["bbox"], palette[obj["color"]])

    img_path = output_dir / f"{task_id}_shapes.png"
    canvas.save(img_path)

    return {
        "task_id": task_id,
        "task_type": "shape_counting",
        "difficulty": difficulty,
        "image_path": str(img_path).replace("\\", "/"),
        "question": f"How many {target_color} {target_shape}s are visible in the image? Answer with only an integer.",
        "ground_truth": str(gt_count),
        "answer_type": "integer",
        "metadata": {
            "condition_name": spec["condition_name"],
            "target_color": target_color,
            "target_shape": target_shape,
            "total_objects_rendered": len(verified_objects),
            "min_visibility_threshold": spec["min_visibility_ratio"],
            "max_overlap_allowed": spec["max_overlap_ratio"],
            "non_overlapping_verified": difficulty == "easy",
            "visibility_verified": True,
            "objects": verified_objects,
        },
    }


def generate_table_lookup_task(task_id: str, difficulty: str, output_dir: Path, rng: random.Random) -> dict:
    """Generates a structured SKU metric grid with verified row-column lookup ground truth."""
    n_rows = {"easy": 4, "medium": 6, "hard": 9}[difficulty]
    cols = ["SKU", "Units", "Price", "Stock"]
    rows = []
    used_skus = set()

    for _ in range(n_rows):
        while True:
            sku = f"SKU-{rng.randint(100, 999)}"
            if sku not in used_skus:
                used_skus.add(sku)
                break
        units = rng.randint(12, 98)
        price = rng.randint(15, 89)
        stock = rng.randint(100, 490)
        rows.append([sku, str(units), str(price), str(stock)])

    target_row = rng.choice(rows)
    target_col_idx = rng.randint(1, 3)
    target_col = cols[target_col_idx]
    gt_val = target_row[target_col_idx]

    fig_h = 2.2 + n_rows * 0.34
    fig, ax = plt.subplots(figsize=(5.6, fig_h), dpi=120)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9 if difficulty != "hard" else 8)
    table.scale(1.0, 1.35 if difficulty != "hard" else 1.2)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2d3748")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r % 2 == 0:
            cell.set_facecolor("#edf2f7")

    plt.tight_layout()
    img_path = output_dir / f"{task_id}_table.png"
    fig.savefig(img_path)
    plt.close(fig)

    return {
        "task_id": task_id,
        "task_type": "table_lookup",
        "difficulty": difficulty,
        "image_path": str(img_path).replace("\\", "/"),
        "question": f"What is the {target_col} value for {target_row[0]}? Answer with only an integer.",
        "ground_truth": gt_val,
        "answer_type": "integer",
        "metadata": {
            "columns": cols,
            "rows": rows,
            "target_sku": target_row[0],
            "target_column": target_col,
        },
    }


def generate_dataset(
    count: int = 9,
    difficulty: str = "medium",
    output_dir: str = "generated_tasks",
    seed: int = 42,
) -> list[dict]:
    """Generates a balanced dataset across bar_chart, shape_counting, and table_lookup for one difficulty."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    builders = [generate_bar_chart_task, generate_shape_counting_task, generate_table_lookup_task]
    tasks = []

    for idx in range(count):
        task_id = f"task_{idx + 1:03d}"
        builder = builders[idx % len(builders)]
        tasks.append(builder(task_id, difficulty, out_path, rng))

    manifest_file = out_path / "manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
    return tasks


def generate_stratified_dataset(
    easy_count: int = 100,
    medium_count: int = 150,
    hard_count: int = 250,
    output_dir: str = "generated_tasks",
    seed: int = 42,
) -> list[dict]:
    """Generates a stratified multi-difficulty benchmark (easy, medium, hard) in one manifest."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    builders = [generate_bar_chart_task, generate_shape_counting_task, generate_table_lookup_task]
    tasks = []
    counter = 1

    for diff, cnt in [("easy", easy_count), ("medium", medium_count), ("hard", hard_count)]:
        for idx in range(cnt):
            task_id = f"task_{counter:04d}_{diff}"
            builder = builders[idx % len(builders)]
            tasks.append(builder(task_id, diff, out_path, rng))
            counter += 1

    manifest_file = out_path / "manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
    return tasks