import json
import random
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

CATEGORIES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
COLORS = {
    "red": (220, 53, 69),
    "blue": (13, 110, 253),
    "green": (25, 135, 84),
    "orange": (253, 126, 20),
    "purple": (111, 66, 193),
}


def generate_bar_chart(task_id: str, out_dir: Path, difficulty: str) -> dict:
    """Generates a synthetic bar chart with strictly unique values and unambiguous ground truth."""
    num_bars = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    labels = random.sample(CATEGORIES, num_bars)

    if difficulty == "hard":
        base = random.randint(50, 80)
        values = random.sample(range(base - 6, base + 7), num_bars)
    else:
        values = random.sample(range(15, 95), num_bars)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    bar_colors = [
        "#2b5c8f" if difficulty != "hard" else random.choice(["#2b5c8f", "#3a7ca5", "#16425b"])
        for _ in labels
    ]
    bars = ax.bar(labels, values, color=bar_colors, edgecolor="black", linewidth=0.8)

    ax.set_title(f"Quarterly Metric Comparison ({task_id})", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(values) + 15)

    if difficulty == "easy":
        ax.bar_label(bars, padding=3, fontsize=9)
    elif difficulty == "medium":
        ax.grid(axis="y", linestyle="--", alpha=0.6)
    else:
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        plt.xticks(rotation=35, ha="right")

    img_filename = f"{task_id}_bar.png"
    img_path = out_dir / img_filename
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close(fig)

    if difficulty == "hard":
        sorted_pairs = sorted(zip(labels, values), key=lambda x: x[1], reverse=True)
        second_highest_label = sorted_pairs[1][0]
        question = "Which category has the SECOND highest bar value? Reply with ONLY the category name."
        answer = second_highest_label
    else:
        max_val = max(values)
        tallest_label = labels[values.index(max_val)]
        question = "Which category has the tallest bar? Reply with ONLY the category name."
        answer = tallest_label

    return {
        "task_id": task_id,
        "task_type": "bar_chart",
        "difficulty": difficulty,
        "image_path": str(img_path.as_posix()),
        "question": question,
        "ground_truth": str(answer),
        "answer_type": "exact_string",
        "metadata": {"labels": labels, "values": values},
    }


def _find_non_overlapping_pos(
    placed: list[tuple[int, int, int]], width: int, height: int, size: int, min_gap: int
) -> tuple[int, int] | None:
    """Finds a valid (x, y) coordinate that never overlaps existing shapes."""
    for _ in range(250):
        x = random.randint(25, width - 25 - size)
        y = random.randint(25, height - 25 - size)
        if all(
            (x + size + min_gap <= px)
            or (px + psize + min_gap <= x)
            or (y + size + min_gap <= py)
            or (py + psize + min_gap <= y)
            for px, py, psize in placed
        ):
            return x, y
    return None


def generate_shape_counting(task_id: str, out_dir: Path, difficulty: str) -> dict:
    """Generates non-overlapping colored shapes so every target object has 100% visual evidence."""
    width, height = 560, 420
    img = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(img)

    requested_shapes = {"easy": 8, "medium": 15, "hard": 22}[difficulty]
    min_gap = {"easy": 12, "medium": 8, "hard": 4}[difficulty]
    target_color = random.choice(list(COLORS.keys()))
    target_shape = random.choice(["circle", "square"])

    placed: list[tuple[int, int, int]] = []
    target_count = 0

    for i in range(requested_shapes):
        if i == 0:
            shape, color_name = target_shape, target_color
        else:
            shape = random.choice(["circle", "square"])
            color_name = random.choice(list(COLORS.keys()))

        size = random.randint(24, 36) if difficulty != "hard" else random.randint(18, 26)
        pos = _find_non_overlapping_pos(placed, width, height, size, min_gap)
        if pos is None:
            continue

        x, y = pos
        placed.append((x, y, size))
        rgb = COLORS[color_name]

        if shape == "circle":
            draw.ellipse([x, y, x + size, y + size], fill=rgb, outline=(20, 20, 20), width=2)
        else:
            draw.rectangle([x, y, x + size, y + size], fill=rgb, outline=(20, 20, 20), width=2)

        if shape == target_shape and color_name == target_color:
            target_count += 1

    img_filename = f"{task_id}_shapes.png"
    img_path = out_dir / img_filename
    img.save(img_path)

    question = f"How many {target_color} {target_shape}s are in the image? Reply with ONLY a single integer."
    return {
        "task_id": task_id,
        "task_type": "shape_counting",
        "difficulty": difficulty,
        "image_path": str(img_path.as_posix()),
        "question": question,
        "ground_truth": str(target_count),
        "answer_type": "integer",
        "metadata": {
            "target_color": target_color,
            "target_shape": target_shape,
            "placed_shapes": len(placed),
            "non_overlapping_verified": True,
        },
    }


def generate_table_lookup(task_id: str, out_dir: Path, difficulty: str) -> dict:
    """Generates a synthetic data table image to test visual OCR & row-column alignment."""
    rows = {"easy": 4, "medium": 6, "hard": 9}[difficulty]
    headers = ["Item Code", "Region", "Units", "Revenue ($)"]
    regions = ["North", "South", "East", "West", "Central"]

    table_data = []
    used_codes = random.sample(range(101, 999), rows)
    for code in used_codes:
        item_code = f"SKU-{code}"
        region = random.choice(regions)
        units = random.randint(10, 250)
        revenue = units * random.randint(12, 45)
        table_data.append([item_code, region, str(units), str(revenue)])

    target_row = random.choice(table_data)
    ask_col = random.choice(["Units", "Revenue ($)"])
    col_idx = 2 if ask_col == "Units" else 3

    fig, ax = plt.subplots(figsize=(6.5, 0.55 * (rows + 1.5)), dpi=130)
    ax.axis("off")
    table = ax.table(cellText=table_data, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9 if difficulty == "hard" else 10)
    table.scale(1, 1.35 if difficulty == "hard" else 1.6)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#212529")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r % 2 == 0 and difficulty != "hard":
            cell.set_facecolor("#f1f3f5")

    img_filename = f"{task_id}_table.png"
    img_path = out_dir / img_filename
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close(fig)

    question = f"In the table, what is the '{ask_col}' value for {target_row[0]}? Reply with ONLY the number."
    return {
        "task_id": task_id,
        "task_type": "table_lookup",
        "difficulty": difficulty,
        "image_path": str(img_path.as_posix()),
        "question": question,
        "ground_truth": target_row[col_idx],
        "answer_type": "integer",
        "metadata": {"target_sku": target_row[0], "column": ask_col},
    }


def generate_dataset(
    count: int = 9, difficulty: str = "medium", output_dir: str = "generated_tasks", seed: int = 42
) -> list[dict]:
    """Generates a balanced dataset of synthetic visual tasks for a single difficulty and saves manifest.json."""
    random.seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    generators = [generate_bar_chart, generate_shape_counting, generate_table_lookup]
    tasks = []

    for i in range(count):
        task_id = f"task_{i + 1:03d}"
        gen_fn = generators[i % len(generators)]
        task_record = gen_fn(task_id, out_path, difficulty)
        tasks.append(task_record)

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
    """Generates a stratified multi-difficulty benchmark (default 500 tasks: 100 easy, 150 medium, 250 hard)."""
    random.seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    generators = [generate_bar_chart, generate_shape_counting, generate_table_lookup]
    plan = [("easy", easy_count), ("medium", medium_count), ("hard", hard_count)]
    tasks = []
    idx = 0

    for diff, cnt in plan:
        for _ in range(cnt):
            idx += 1
            task_id = f"task_{idx:04d}"
            gen_fn = generators[(idx - 1) % len(generators)]
            tasks.append(gen_fn(task_id, out_path, diff))

    manifest_path = out_path / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)

    return tasks