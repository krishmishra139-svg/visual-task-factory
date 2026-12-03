import json
from pathlib import Path


def _is_similar_color_task(task: dict) -> bool:
    meta = task.get("metadata", {})
    if task.get("task_type") != "shape_counting":
        return False
    target = meta.get("target_color", "")
    present_colors = {o.get("color", "") for o in meta.get("objects", [])}
    similar_pairs = [
        {"red", "crimson"},
        {"blue", "navy"},
        {"green", "teal"},
    ]
    return any(target in pair and len(pair & present_colors) == 2 for pair in similar_pairs)


def _max_scene_occlusion(task: dict) -> float:
    objs = task.get("metadata", {}).get("objects", [])
    if not objs:
        return 0.0
    return round(max(1.0 - float(o.get("visible_ratio", 1.0)) for o in objs), 4)


def analyze_evaluation_report(
    report_path: str,
    manifest_path: str,
    output_json_path: str = "submission_artifacts/model_analysis_report.json",
    output_md_path: str = "submission_artifacts/MODEL_ANALYSIS.md",
) -> dict:
    """
    Produces deep behavioral analysis from an evaluation report + task manifest:
      1. Best-performing visual task domain vs. highest-error visual task domain
      2. Difficulty gradient impact (easy -> medium -> hard accuracy drop & 95% CIs)
      3. Similar visual element confusion (similar-color distractors vs. distinct colors)
      4. Occlusion, clutter & visual complexity impact (non-overlapping vs. occluded scenes)
      5. Representative failure examples with ground truth, model prediction & visual context
    """
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    tasks = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    task_lookup = {t["task_id"]: t for t in tasks}

    by_type = report.get("accuracy_by_task_type", {})
    by_diff = report.get("accuracy_by_difficulty", {})
    detailed = report.get("detailed_results", [])

    # 1. Best vs. Worst Task Domain
    ranked_types = sorted(by_type.items(), key=lambda kv: kv[1].get("accuracy_pct", 0.0), reverse=True)
    best_domain = ranked_types[0] if ranked_types else ("N/A", {"accuracy_pct": 0.0, "ci_95_pct": [0.0, 0.0]})
    worst_domain = ranked_types[-1] if ranked_types else ("N/A", {"accuracy_pct": 0.0, "ci_95_pct": [0.0, 0.0]})

    # 2. Difficulty Gradient Impact
    easy_acc = by_diff.get("easy", {}).get("accuracy_pct", 0.0)
    med_acc = by_diff.get("medium", {}).get("accuracy_pct", 0.0)
    hard_acc = by_diff.get("hard", {}).get("accuracy_pct", 0.0)
    easy_to_hard_drop = round(easy_acc - hard_acc, 2)

    # 3. Similar Visual Element Confusion (Shape Counting: similar-color pairs vs. distinct palette)
    sim_color_stats = {"total": 0, "passed": 0}
    distinct_color_stats = {"total": 0, "passed": 0}

    # 4. Occlusion & Clutter Impact (Non-overlapping 0% occlusion vs. Controlled/Partial Occlusion > 0%)
    unoccluded_stats = {"total": 0, "passed": 0}
    occluded_stats = {"total": 0, "passed": 0}
    high_clutter_stats = {"total": 0, "passed": 0}  # >= 15 objects in scene

    representative_failures = []

    for row in detailed:
        tid = row["task_id"]
        t_obj = task_lookup.get(tid, {})
        passed = bool(row.get("passed"))

        if row.get("task_type") == "shape_counting":
            if _is_similar_color_task(t_obj):
                sim_color_stats["total"] += 1
                sim_color_stats["passed"] += int(passed)
            else:
                distinct_color_stats["total"] += 1
                distinct_color_stats["passed"] += int(passed)

            max_occ = _max_scene_occlusion(t_obj)
            if max_occ == 0.0:
                unoccluded_stats["total"] += 1
                unoccluded_stats["passed"] += int(passed)
            else:
                occluded_stats["total"] += 1
                occluded_stats["passed"] += int(passed)

            n_objs = t_obj.get("metadata", {}).get("total_objects_rendered", 0)
            if n_objs >= 15:
                high_clutter_stats["total"] += 1
                high_clutter_stats["passed"] += int(passed)

        # Collect up to 2 representative failure examples per task type
        if not passed:
            existing_for_type = [f for f in representative_failures if f["task_type"] == row["task_type"]]
            if len(existing_for_type) < 2:
                meta = t_obj.get("metadata", {})
                context_note = ""
                if row["task_type"] == "shape_counting":
                    context_note = (
                        f"Condition: {meta.get('condition_name')}; "
                        f"Objects rendered: {meta.get('total_objects_rendered')}; "
                        f"Max occlusion: {_max_scene_occlusion(t_obj):.1%}; "
                        f"Similar-color distractors: {_is_similar_color_task(t_obj)}"
                    )
                elif row["task_type"] == "bar_chart":
                    context_note = f"Values: {meta.get('values')}; Labels: {meta.get('labels')}"
                elif row["task_type"] == "table_lookup":
                    context_note = f"Rows: {len(meta.get('rows', []))}; Target: {meta.get('target_sku')} -> {meta.get('target_column')}"

                representative_failures.append({
                    "task_id": tid,
                    "task_type": row["task_type"],
                    "difficulty": row["difficulty"],
                    "image_path": t_obj.get("image_path", ""),
                    "question": row["question"],
                    "ground_truth": row["ground_truth"],
                    "model_raw_output": row["model_raw_output"],
                    "model_normalized": row["model_normalized"],
                    "outcome_group": row.get("outcome_group", "model_mistake"),
                    "failure_category": row.get("failure_category"),
                    "visual_complexity_context": context_note,
                })

    def _pct(d: dict) -> float:
        return round((d["passed"] / d["total"]) * 100, 2) if d["total"] else 0.0

    sim_acc = _pct(sim_color_stats)
    dist_acc = _pct(distinct_color_stats)
    unocc_acc = _pct(unoccluded_stats)
    occ_acc = _pct(occluded_stats)
    clutter_acc = _pct(high_clutter_stats)

    analysis = {
        "model_evaluated": report.get("model_requested") or report.get("model_evaluated"),
        "provider": report.get("provider"),
        "total_tasks": report.get("total_tasks"),
        "overall_accuracy_pct": report.get("overall_accuracy_pct"),
        "overall_ci_95_pct": report.get("overall_ci_95_pct"),
        "task_domain_findings": {
            "best_performing_domain": {
                "task_type": best_domain[0],
                "accuracy_pct": best_domain[1].get("accuracy_pct"),
                "ci_95_pct": best_domain[1].get("ci_95_pct"),
            },
            "highest_error_domain": {
                "task_type": worst_domain[0],
                "accuracy_pct": worst_domain[1].get("accuracy_pct"),
                "ci_95_pct": worst_domain[1].get("ci_95_pct"),
            },
            "all_domains": by_type,
        },
        "difficulty_impact": {
            "easy_accuracy_pct": easy_acc,
            "medium_accuracy_pct": med_acc,
            "hard_accuracy_pct": hard_acc,
            "accuracy_drop_easy_to_hard_pct": easy_to_hard_drop,
            "monotonic_degradation_observed": easy_acc >= med_acc >= hard_acc,
            "by_difficulty": by_diff,
        },
        "visual_confusion_and_occlusion_effects": {
            "distinct_color_shapes_accuracy_pct": dist_acc,
            "similar_color_distractor_accuracy_pct": sim_acc,
            "similar_color_confusion_drop_pct": round(dist_acc - sim_acc, 2),
            "unoccluded_shapes_accuracy_pct": unocc_acc,
            "occluded_shapes_accuracy_pct": occ_acc,
            "occlusion_accuracy_drop_pct": round(unocc_acc - occ_acc, 2),
            "high_clutter_15plus_objects_accuracy_pct": clutter_acc,
        },
        "representative_failure_examples": representative_failures,
    }

    Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    # Generate human-readable Markdown analysis report
    md_lines = [
        f"# Model Behavioral & Error Analysis (`{analysis['model_evaluated']}`)",
        "",
        f"- **Provider:** `{analysis['provider']}` | **Tasks Evaluated:** `{analysis['total_tasks']}`",
        f"- **Overall Accuracy:** `{analysis['overall_accuracy_pct']}%` (95% Wilson CI: `{analysis['overall_ci_95_pct']}`)",
        "",
        "## 1. Visual Task Strengths & Weaknesses",
        f"- **Best Performing Domain:** `{best_domain[0]}` — **{best_domain[1].get('accuracy_pct')}%** (95% CI: `{best_domain[1].get('ci_95_pct')}`)",
        f"- **Highest-Error Domain:** `{worst_domain[0]}` — **{worst_domain[1].get('accuracy_pct')}%** (95% CI: `{worst_domain[1].get('ci_95_pct')}`)",
        "",
        "| Task Domain | Passed / Total | Accuracy | 95% Wilson CI |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k, st in by_type.items():
        md_lines.append(f"| `{k}` | {st['passed']}/{st['total']} | {st['accuracy_pct']}% | `{st['ci_95_pct']}` |")

    md_lines.extend([
        "",
        "## 2. Impact of Difficulty Scaling (`easy` → `medium` → `hard`)",
        f"- **Easy:** `{easy_acc}%` → **Medium:** `{med_acc}%` → **Hard:** `{hard_acc}%` (Total degradation: **-{easy_to_hard_drop}%**)",
        "",
        "| Difficulty Tier | Passed / Total | Accuracy | 95% Wilson CI |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for d_key in ("easy", "medium", "hard"):
        if d_key in by_diff:
            st = by_diff[d_key]
            md_lines.append(f"| `{d_key}` | {st['passed']}/{st['total']} | {st['accuracy_pct']}% | `{st['ci_95_pct']}` |")

    md_lines.extend([
        "",
        "## 3. Similar Element Confusion, Occlusion & Clutter Effects",
        f"- **Color Distractor Confusion:** Distinct-color scenes achieved **{dist_acc}%** vs. **{sim_acc}%** when similar color pairs (`red`/`crimson`, `blue`/`navy`, `green`/`teal`) co-occurred (**-{round(dist_acc - sim_acc, 2)}%** drop).",
        f"- **Occlusion Degradation:** Non-overlapping scenes (`0%` occlusion) achieved **{unocc_acc}%** vs. **{occ_acc}%** on controlled/partial occlusion scenes (**-{round(unocc_acc - occ_acc, 2)}%** drop).",
        f"- **High-Density Clutter (`>= 15` objects):** Accuracy dropped to **{clutter_acc}%** under dense multi-object clutter.",
        "",
        "## 4. Representative Failure Examples",
    ])

    for ex in representative_failures:
        md_lines.extend([
            f"### `{ex['task_id']}` (`{ex['task_type']}` | `{ex['difficulty']}`)",
            f"- **Image:** `{ex['image_path']}`",
            f"- **Question:** {ex['question']}",
            f"- **Ground Truth:** `{ex['ground_truth']}` | **Model Output:** `{ex['model_raw_output']}` (Normalized: `{ex['model_normalized']}`)",
            f"- **Failure Category:** `{ex['failure_category']}`",
            f"- **Visual Context:** {ex['visual_complexity_context']}",
            "",
        ])

    Path(output_md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_md_path).write_text("\n".join(md_lines), encoding="utf-8")
    return analysis