import click
from generator import generate_dataset, generate_stratified_dataset
from evaluator import evaluate_dataset, evaluate_multiseed, compare_models, benchmark_models_repeated
from validator import validate_dataset, run_mutation_suite
from analyzer import analyze_evaluation_report


@click.group()
def cli():
    """Visual Task Factory CLI: Generate synthetic visual tasks & benchmark frontier multimodal AI."""
    pass


@cli.command()
@click.option("--count", default=9, show_default=True, help="Number of visual tasks to generate.")
@click.option("--difficulty", type=click.Choice(["easy", "medium", "hard"]), default="medium", show_default=True)
@click.option("--output-dir", default="generated_tasks", show_default=True)
@click.option("--seed", default=42, show_default=True)
def generate(count, difficulty, output_dir, seed):
    """Generate synthetic images and verified ground-truth manifest for a single difficulty."""
    tasks = generate_dataset(count=count, difficulty=difficulty, output_dir=output_dir, seed=seed)
    click.secho(f"[OK] Generated {len(tasks)} '{difficulty}' tasks in '{output_dir}/'.", fg="green")


@cli.command("generate-benchmark")
@click.option("--easy", default=100, show_default=True, help="Number of easy tasks.")
@click.option("--medium", default=150, show_default=True, help="Number of medium tasks.")
@click.option("--hard", default=250, show_default=True, help="Number of hard tasks.")
@click.option("--output-dir", default="generated_tasks", show_default=True)
@click.option("--seed", default=42, show_default=True)
def generate_benchmark(easy, medium, hard, output_dir, seed):
    """Generate a stratified multi-difficulty benchmark (default 500 tasks: 100 easy, 150 medium, 250 hard)."""
    tasks = generate_stratified_dataset(
        easy_count=easy, medium_count=medium, hard_count=hard, output_dir=output_dir, seed=seed
    )
    click.secho(
        f"[OK] Generated {len(tasks)} stratified tasks ({easy} easy, {medium} medium, {hard} hard) in '{output_dir}/'.",
        fg="green",
    )


@cli.command("validate")
@click.option("--manifest", default="generated_tasks/manifest.json", show_default=True)
@click.option("--report", default="generated_tasks/validation_report.json", show_default=True)
@click.option(
    "--clean-manifest",
    default=None,
    help="Optional output path to write a filtered manifest containing only visually verified tasks.",
)
def validate_cmd(manifest, report, clean_manifest):
    """Independently validate rendered PNGs, occlusion, chart heights, table cells, and ground-truth answers."""
    summary = validate_dataset(
        manifest_path=manifest, report_path=report, clean_manifest_path=clean_manifest
    )
    click.secho("\n=== Independent Visual Validation Report ===", fg="cyan", bold=True)
    click.echo(
        f"Accepted: {summary['accepted_tasks']}/{summary['total_tasks']} ({summary['pass_rate_pct']}%) "
        f"| Rejected: {summary['rejected_tasks']}"
    )
    if summary["rejection_reason_summary"]:
        click.echo("\nRecorded Rejection Reasons:")
        for code, cnt in summary["rejection_reason_summary"].items():
            click.echo(f"  - {code}: {cnt}")
    click.secho(f"\n[OK] Validation report saved to '{report}'.", fg="green")


@cli.command("mutation-test")
@click.option("--report", default="submission_artifacts/mutation_testing_report.json", show_default=True)
def mutation_test_cmd(report):
    """Inject 12 deliberate faults across data, PNG pixels, generator & validator and verify 100% kill rate."""
    summary = run_mutation_suite(report_path=report)
    click.secho("\n=== Mutation Testing Report ===", fg="cyan", bold=True)
    click.echo(
        f"Mutation Score: {summary['mutation_score_pct']}% "
        f"({summary['mutants_killed']}/{summary['total_mutants']} killed, {summary['mutants_survived']} survived)"
    )
    for row in summary["mutant_results"]:
        status = "KILLED" if row["killed"] else "SURVIVED"
        click.echo(f"  - [{status}] {row['mutant_id']} -> {row['detected_rejection_codes']}")
    click.secho(f"\n[OK] Mutation report saved to '{report}'.", fg="green")


@cli.command()
@click.option("--manifest", default="live_eval_tasks/manifest.json", show_default=True)
@click.option("--report", default="submission_artifacts/live_eval_report.json", show_default=True)
@click.option("--model", default="gemini-3.5-flash-lite", show_default=True)
@click.option(
    "--provider",
    type=click.Choice(["auto", "gemini", "groq"]),
    default="auto",
    show_default=True,
    help="Target API provider ('auto', 'gemini', or 'groq').",
)
@click.option("--count", default=9, show_default=True, help="Tasks to auto-generate if manifest does not exist.")
@click.option("--timeout", "timeout_sec", default=30.0, show_default=True, help="Per-request API timeout in seconds.")
@click.option("--max-retries", default=3, show_default=True, help="Maximum retry attempts on transient errors.")
@click.option("--dry-run", is_flag=True, help="Run offline simulation baseline (explicitly labeled as simulated).")
def evaluate(manifest, report, model, provider, count, timeout_sec, max_retries, dry_run):
    """
    Real frontier model evaluation (or explicit --dry-run offline baseline):
      1. Verifies API credentials & model availability up front
      2. Auto-generates & validates manifest if missing
      3. Enforces strict 1-key JSON parsing & returned model ID verification
      4. Saves complete reproducible report
    """
    summary = evaluate_dataset(
        manifest_path=manifest,
        report_path=report,
        model_name=model,
        provider=provider,
        dry_run=dry_run,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        auto_generate_count=count,
    )
    rel = summary["reliability_summary"]
    repro = summary["reproducibility_metadata"]
    e2e_ci = rel["end_to_end_ci_95_pct"]
    ans_ci = rel["answered_only_ci_95_pct"]

    click.secho(
        f"\n=== [{summary['evaluation_type']}] ({summary['provider']} / {summary['model_requested']}) ===",
        fg="cyan",
        bold=True,
    )
    click.echo(f"Run ID: {repro['run_id']} | Manifest SHA-256: {repro['manifest_sha256'][:16]}...")
    click.echo(
        f"Returned API Model(s): {', '.join(summary['models_returned_by_api']) or 'None'} "
        f"| Identity Status: {summary['model_identity_status']} "
        f"| Strict JSON Compliance: {summary['strict_json_compliance_pct']}%"
    )
    click.echo(
        f"Answered-Only Accuracy: {rel['answered_only_accuracy_pct']}% ({rel['model_correct']}/{rel['valid_model_responses']}) "
        f"| 95% CI: [{ans_ci[0]}%, {ans_ci[1]}%]"
    )
    click.echo(
        f"End-to-End Accuracy:    {rel['end_to_end_accuracy_pct']}% ({rel['model_correct']}/{summary['total_tasks']}) "
        f"| 95% CI: [{e2e_ci[0]}%, {e2e_ci[1]}%]"
    )
    click.echo(
        f"Separated Outcomes -> Correct: {rel['model_correct']} | Visual Mistakes: {rel['model_visual_mistakes']} "
        f"| Format Failures: {rel['format_compliance_failures']} | API/Identity Failures: {rel['api_or_identity_failures']}"
    )
    click.echo(f"Avg Latency: {summary['avg_latency_ms']} ms | Tokens: {summary['total_token_usage']}")

    if summary["api_failure_analysis"]:
        click.echo("\nAPI / Model Identity Failures:")
        for reason, cnt in summary["api_failure_analysis"].items():
            click.echo(f"  - {reason}: {cnt}")
    if summary["format_failure_analysis"]:
        click.echo("\nStrict JSON / Format Compliance Failures:")
        for reason, cnt in summary["format_failure_analysis"].items():
            click.echo(f"  - {reason}: {cnt}")
    if summary["model_mistake_analysis"]:
        click.echo("\nModel Visual Reasoning Mistakes:")
        for reason, cnt in summary["model_mistake_analysis"].items():
            click.echo(f"  - {reason}: {cnt}")

    click.secho(f"\n[OK] Full reproducible report saved to '{report}'.", fg="green")


@cli.command("eval-multiseed")
@click.option("--seeds", default="42,101,202", show_default=True, help="Comma-separated random seeds.")
@click.option("--easy", default=50, show_default=True, help="Easy tasks per seed.")
@click.option("--medium", default=60, show_default=True, help="Medium tasks per seed.")
@click.option("--hard", default=90, show_default=True, help="Hard tasks per seed.")
@click.option("--output-dir", default="multiseed_benchmark", show_default=True)
@click.option("--report", default="submission_artifacts/multiseed_statistical_report.json", show_default=True)
@click.option("--model", default="offline-simulated-baseline", show_default=True)
@click.option("--live", is_flag=True, help="Use live API instead of offline statistical baseline.")
def eval_multiseed_cmd(seeds, easy, medium, hard, output_dir, report, model, live):
    """Run multi-seed statistical evaluation (default: 3 seeds x 200 tasks = 600 tasks) with mean, SD & 95% CIs."""
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    summary = evaluate_multiseed(
        seeds=seed_list,
        easy_per_seed=easy,
        medium_per_seed=medium,
        hard_per_seed=hard,
        output_dir=output_dir,
        report_path=report,
        model_name=model,
        dry_run=not live,
    )
    ci = summary["pooled_ci_95_pct"]
    click.secho(
        f"\n=== [{summary['evaluation_type']}] ({summary['total_tasks_evaluated']} tasks across {len(seed_list)} seeds) ===",
        fg="cyan",
        bold=True,
    )
    click.echo(
        f"Mean Accuracy: {summary['mean_accuracy_pct']}% ± {summary['std_dev_across_seeds_pct']}% SD "
        f"| Pooled 95% CI: [{ci[0]}%, {ci[1]}%]"
    )
    click.secho(f"\n[OK] Multi-seed statistical report saved to '{report}'.", fg="green")


@cli.command()
@click.option("--manifest", default="live_multi_model/manifest.json", show_default=True)
@click.option(
    "--models",
    default="gemini-3.5-flash-lite,gemini-2.5-flash,groq/meta-llama/llama-4-scout-17b-16e-instruct",
    show_default=True,
    help="Comma-separated list of 3+ vision models across Google Gemini and Groq Cloud.",
)
@click.option("--output", default="submission_artifacts/live_cross_family_comparison.json", show_default=True)
@click.option("--count", default=9, show_default=True, help="Tasks to auto-generate if manifest does not exist.")
@click.option("--timeout", "timeout_sec", default=30.0, show_default=True)
@click.option("--max-retries", default=3, show_default=True)
@click.option("--dry-run", is_flag=True, help="Run cross-family comparison in offline simulation mode.")
def compare(manifest, models, output, count, timeout_sec, max_retries, dry_run):
    """Benchmark 3+ Google Gemini and Groq Cloud vision models on identical inputs."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    summary = compare_models(
        manifest_path=manifest,
        models=model_list,
        comparison_path=output,
        dry_run=dry_run,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        auto_generate_count=count,
    )
    click.secho(f"\n=== [{summary['evaluation_type']}] ===", fg="cyan", bold=True)
    for row in summary["models_compared"]:
        ci = row["end_to_end_ci_95_pct"]
        acc_str = f"{row['end_to_end_accuracy_pct']}%" if row["end_to_end_accuracy_pct"] is not None else "QUARANTINED"
        click.echo(
            f"  - [{row['provider']}] {row['model_requested']} (returned: {', '.join(row['models_returned_by_api']) or 'None'}): "
            f"{acc_str} ({row['passed']}, 95% CI {ci}) "
            f"| Visual Mistakes: {row['model_visual_mistakes']} | Format Errors: {row['format_compliance_failures']} | API Errors: {row['api_or_identity_failures']}"
        )
    click.secho(f"\n[OK] Comparison matrix saved to '{output}'.", fg="green")


@cli.command("benchmark-scale")
@click.option(
    "--models",
    default="gemini-3.5-flash-lite,gemini-2.5-flash,groq/meta-llama/llama-4-scout-17b-16e-instruct",
    show_default=True,
    help="Comma-separated list of 3+ vision models.",
)
@click.option("--easy", default=30, show_default=True, help="Easy tasks per run.")
@click.option("--medium", default=35, show_default=True, help="Medium tasks per run.")
@click.option("--hard", default=35, show_default=True, help="Hard tasks per run.")
@click.option("--runs", default=2, show_default=True, help="Number of repeated runs per model.")
@click.option("--output-dir", default="live_scale_benchmark", show_default=True)
@click.option("--report", default="submission_artifacts/live_multimodel_scale_report.json", show_default=True)
@click.option("--timeout", "timeout_sec", default=30.0, show_default=True)
@click.option("--max-retries", default=3, show_default=True)
@click.option("--dry-run", is_flag=True, help="Run in offline simulation mode.")
def benchmark_scale_cmd(models, easy, medium, hard, runs, output_dir, report, timeout_sec, max_retries, dry_run):
    """Benchmark 3+ vision models across 100-200 stratified tasks (all 3 families & difficulties) and repeated runs."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    summary = benchmark_models_repeated(
        models=model_list,
        easy_count=easy,
        medium_count=medium,
        hard_count=hard,
        runs=runs,
        output_dir=output_dir,
        report_path=report,
        dry_run=dry_run,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    click.secho(f"\n=== [{summary['evaluation_type']}] ===", fg="cyan", bold=True)
    for row in summary["models_benchmarked"]:
        click.echo(
            f"  - {row['model_requested']}: {row['mean_end_to_end_accuracy_pct']}% ± {row['std_dev_across_runs_pct']}% SD "
            f"(95% CI {row['pooled_end_to_end_ci_95_pct']}) | Visual Mistakes: {row['total_visual_mistakes']} "
            f"| Format Errors: {row['total_format_errors']} | API/ID Errors: {row['total_api_or_identity_errors']}"
        )
    click.secho(f"\n[OK] Scale benchmark saved to '{report}'.", fg="green")


@cli.command("analyze")
@click.option("--report", default="submission_artifacts/benchmark_500_report.json", show_default=True)
@click.option("--manifest", default="generated_tasks/manifest.json", show_default=True)
@click.option("--output-json", default="submission_artifacts/model_analysis_report.json", show_default=True)
@click.option("--output-md", default="submission_artifacts/MODEL_ANALYSIS.md", show_default=True)
def analyze_cmd(report, manifest, output_json, output_md):
    """Generate deep behavioral analysis (best/worst tasks, difficulty drop, occlusion/color confusion & failure cases)."""
    summary = analyze_evaluation_report(
        report_path=report, manifest_path=manifest, output_json_path=output_json, output_md_path=output_md
    )
    dom = summary["task_domain_findings"]
    diff = summary["difficulty_impact"]
    vis = summary["visual_confusion_and_occlusion_effects"]

    click.secho("\n=== Behavioral Model Analysis ===", fg="cyan", bold=True)
    click.echo(f"Best Task Domain:   {dom['best_performing_domain']['task_type']} ({dom['best_performing_domain']['accuracy_pct']}%)")
    click.echo(f"Worst Task Domain:  {dom['highest_error_domain']['task_type']} ({dom['highest_error_domain']['accuracy_pct']}%)")
    click.echo(f"Difficulty Impact:  Easy {diff['easy_accuracy_pct']}% -> Medium {diff['medium_accuracy_pct']}% -> Hard {diff['hard_accuracy_pct']}%")
    click.echo(f"Color Confusion:    Distinct {vis['distinct_color_shapes_accuracy_pct']}% vs. Similar Colors {vis['similar_color_distractor_accuracy_pct']}%")
    click.echo(f"Occlusion Impact:   Unoccluded {vis['unoccluded_shapes_accuracy_pct']}% vs. Occluded {vis['occluded_shapes_accuracy_pct']}%")
    click.secho(f"[OK] Saved JSON analysis to '{output_json}' and Markdown report to '{output_md}'.", fg="green")


@cli.command("reproduce")
@click.option("--live", is_flag=True, help="Also execute live frontier model comparison after offline reproducibility checks.")
@click.pass_context
def reproduce_cmd(ctx, live):
    """
    Offline reproducibility pipeline (explicitly labeled as offline baseline; pass --live for real API evaluation):
      1. Generate 500 stratified tasks & ground-truth questions
      2. Independently validate reference answers & PNG pixels (OCR + pixel masks)
      3. Run 12-mutant testing suite (100% mutant kill verification)
      4. Run explicitly labeled offline simulation baseline & 600-task multi-seed CI benchmark
      5. Generate final behavioral model analysis report
    """
    click.secho("\n[Step 1/5] Generating 500-task stratified visual benchmark...", fg="cyan", bold=True)
    ctx.invoke(generate_benchmark, easy=100, medium=150, hard=250, output_dir="generated_tasks", seed=42)

    click.secho("\n[Step 2/5] Running independent post-render visual validation...", fg="cyan", bold=True)
    ctx.invoke(
        validate_cmd,
        manifest="generated_tasks/manifest.json",
        report="submission_artifacts/independent_visual_validation_report.json",
        clean_manifest="generated_tasks/verified_manifest.json",
    )

    click.secho("\n[Step 3/5] Running 12-mutant testing suite...", fg="cyan", bold=True)
    ctx.invoke(mutation_test_cmd, report="submission_artifacts/mutation_testing_report.json")

    click.secho("\n[Step 4/5] Running offline simulation baseline & 600-task multi-seed statistical benchmark...", fg="cyan", bold=True)
    ctx.invoke(
        evaluate,
        manifest="generated_tasks/verified_manifest.json",
        report="submission_artifacts/benchmark_500_report.json",
        model="offline-simulated-baseline",
        provider="auto",
        count=9,
        timeout_sec=30.0,
        max_retries=3,
        dry_run=True,
    )
    ctx.invoke(
        eval_multiseed_cmd,
        seeds="42,101,202",
        easy=50,
        medium=60,
        hard=90,
        output_dir="multiseed_benchmark",
        report="submission_artifacts/multiseed_statistical_report.json",
        model="offline-simulated-baseline",
        live=False,
    )
    if live:
        click.secho("\n[Live Step] Running real frontier model cross-provider evaluation...", fg="yellow", bold=True)
        ctx.invoke(
            compare,
            manifest="live_multi_model/manifest.json",
            models="gemini-3.5-flash-lite,gemini-2.5-flash,groq/meta-llama/llama-4-scout-17b-16e-instruct",
            output="submission_artifacts/live_cross_family_comparison.json",
            count=9,
            timeout_sec=30.0,
            max_retries=3,
            dry_run=False,
        )

    click.secho("\n[Step 5/5] Generating deep behavioral model analysis & failure report...", fg="cyan", bold=True)
    ctx.invoke(
        analyze_cmd,
        report="submission_artifacts/benchmark_500_report.json",
        manifest="generated_tasks/verified_manifest.json",
        output_json="submission_artifacts/model_analysis_report.json",
        output_md="submission_artifacts/MODEL_ANALYSIS.md",
    )
    click.secho("\n[DONE] Complete reproducible pipeline finished. All artifacts saved in 'submission_artifacts/'.", fg="green", bold=True)


@cli.command("run-all")
@click.option("--count", default=9, show_default=True)
@click.option("--difficulty", type=click.Choice(["easy", "medium", "hard"]), default="hard", show_default=True)
@click.option("--model", default="gemini-3.5-flash-lite", show_default=True)
@click.option(
    "--provider",
    type=click.Choice(["auto", "gemini", "groq"]),
    default="auto",
    show_default=True,
)
@click.option("--dry-run", is_flag=True, help="Use offline simulator instead of live API.")
@click.pass_context
def run_all(ctx, count, difficulty, model, provider, dry_run):
    """End-to-end pipeline: Generate tasks + Validate visually + Evaluate AI + Save report."""
    ctx.invoke(generate, count=count, difficulty=difficulty)
    ctx.invoke(validate_cmd)
    ctx.invoke(evaluate, model=model, provider=provider, count=count, dry_run=dry_run)


if __name__ == "__main__":
    cli()