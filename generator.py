import json
import os
import random
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

CATEGORIES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
COLORS = {
    "red": (220, 53, 69),
    "blue": (13, 110, 253),
    "green": (25, 135, 84),
    "orange": (253, 126, 20),
    "purple": (111, 66, 193),
}


def generate_bar_chart(task_id: str, out_dir: Path, difficulty: str) -> dict:
    """Generates a synthetic bar chart with guaranteed ground-truth answers."""
    num_bars = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
    labels = random.sample(CATEGORIES, num_bars)

    if difficulty == "hard":
        # Close values and rotated labels create realistic visual edge cases
        base = random.randint(40, 80)
        values = [base + random.choice([-4, -2, -1, 1, 2, 3, 5]) for _ in range(num_bars)]
        # Ensure a unique maximum so ground truth is unambiguous
        max_idx = random.randint(0, num_bars - 1)
        values[max_idx] = max(values) + 2
    else:
        values = random.sample(range(15, 95), num_bars)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    bar_colors = ["#2b5c8f" if difficulty != "hard" else random.choice(["#2b5c8f", "#3a7ca5", "#16425b"]) for _ in labels]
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

    # Pick question variant based on difficulty
    if difficulty == "hard":
        sorted_pairs = sorted(zip(labels, values), key=lambda x: x[1], reverse=True)
        second_highest_label = sorted_pairs[1][0]
        question = "Which category has the SECOND highest bar value? Reply with ONLY the category name."
        answer = second_highest_label
        answer_type = "exact_string"
    else:
        max_val = max(values)
        tallest_label = labels[values.index(max_val)]
        question = "Which category has the tallest bar? Reply with ONLY the category name."
        answer = tallest_label
        answer_type = "exact_string"

    return {
        "task_id": task_id,
        "task_type": "bar_chart",
        "difficulty": difficulty,
        "image_path": str(img_path),
        "question": question,
        "ground_truth": str(answer),
        "answer_type": answer_type,
        "metadata": {"labels": labels, "values": values},
    }


def generate_shape_counting(task_id: str, out_dir: Path, difficulty: str) -> dict:
    """Generates an image with colored circles and squares to test visual counting."""
    width, height = 500, 400
    img = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(img)

    total_shapes = {"easy": 8, "medium": 15, "hard": 24}[difficulty]
    target_color = random.choice(list(COLORS.keys()))
    target_shape = random.choice(["circle", "square"])

    placed = []
    target_count = 0

    for _ in range(total_shapes):
        shape = random.choice(["circle", "square"])
        color_name = random.choice(list(COLORS.keys()))
        size = random.randint(22, 36) if difficulty != "hard" else random.randint(16, 28)

        # Keep shapes inside canvas; allow partial overlap on hard mode
        for _attempt in range(30):
            x = random.randint(30, width - 30 - size)
            y = random.randint(30, height - 30 - size)
            min_dist = 12 if difficulty == "hard" else size + 8
            if all(abs(x - px) > min_dist or abs(y - py) > min_dist for px, py in placed):
                placed.append((x, y))
                break

        rgb = COLORS[color_name]
        if shape == "circle":
            draw.ellipse([x, y, x + size, y + size], fill=rgb, outline=(20, 20, 20), width=2)
        else:
            draw.rectangle([x, y, x + size, y + size], fill=rgb, outline=(20, 20, 20), width=2)

        if shape == target_shape and color_name == target_color:
            target_count += 1

    # Guarantee at least 1 target object exists
    if target_count == 0:
        x, y, size = 220, 180, 28
        rgb = COLORS[target_color]
        if target_shape == "circle":
            draw.ellipse([x, y, x + size, y + size], fill=rgb, outline=(20, 20, 20), width=2)
        else:
            draw.rectangle([x, y, x + size, y + size], fill=rgb, outline=(20, 20, 20), width=2)
        target_count = 1

    img_filename = f"{task_id}_shapes.png"
    img_path = out_dir / img_filename
    img.save(img_path)

    question = f"How many {target_color} {target_shape}s are in the image? Reply with ONLY a single integer."
    return {
        "task_id": task_id,
        "task_type": "shape_counting",
        "difficulty": difficulty,
        "image_path": str(img_path),
        "question": question,
        "ground_truth": str(target_count),
        "answer_type": "integer",
        "metadata": {"target_color": target_color, "target_shape": target_shape, "total_shapes": total_shapes},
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

    # Subtle row shading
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
        "image_path": str(img_path),
        "question": question,
        "ground_truth": target_row[col_idx],
        "answer_type": "integer",
        "metadata": {"target_sku": target_row[0], "column": ask_col},
    }


def generate_dataset(count: int = 9, difficulty: str = "medium", output_dir: str = "generated_tasks", seed: int = 42) -> list[dict]:
    """Generates a balanced dataset of synthetic visual tasks and saves manifest.json."""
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