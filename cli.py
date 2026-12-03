import click
from generator import generate_dataset, generate_stratified_dataset
from evaluator import evaluate_dataset, evaluate_multiseed, compare_models
from validator import validate_dataset, run_mutation_suite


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
    """Inject deliberate errors into generator/validator artifacts and verify 100% mutant kill rate."""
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
@click.option("--manifest", default="generated_tasks/manifest.json", show_default=True)
@click.option("--report", default="generated_tasks/eval_report.json", show_default=True)
@click.option("--model", default="gemini-3.5-flash-lite", show_default=True)
@click.option(
    "--provider",
    type=click.Choice(["auto", "gemini", "openrouter", "groq"]),
    default="auto",
    show_default=True,
    help="Target API provider ('auto', 'gemini', 'openrouter', or 'groq').",
)
@click.option("--timeout", "timeout_sec", default=30.0, show_default=True, help="Per-request API timeout in seconds.")
@click.option("--max-retries", default=3, show_default=True, help="Maximum retry attempts on transient errors.")
@click.option("--dry-run", is_flag=True, help="Run offline baseline simulator without calling live API.")
def evaluate(manifest, report, model, provider, timeout_sec, max_retries, dry_run):
    """Evaluate a multimodal AI model with strict JSON parsing, identity verification & separated error reporting."""
    summary = evaluate_dataset(
        manifest_path=manifest,
        report_path=report,
        model_name=model,
        provider=provider,
        dry_run=dry_run,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    rel = summary["reliability_summary"]
    repro = summary["reproducibility_metadata"]
    e2e_ci = rel["end_to_end_ci_95_pct"]
    ans_ci = rel["answered_only_ci_95_pct"]

    click.secho(
        f"\n=== Evaluation Report ({summary['provider']} / {summary['model_requested']} | {summary['sample_tier']}) ===",
        fg="cyan",
        bold=True,
    )
    click.echo(f"Run ID: {repro['run_id']} | Manifest SHA-256: {repro['manifest_sha256'][:16]}...")
    click.echo(
        f"Returned API Model(s): {', '.join(summary['models_returned_by_api']) or 'None'} "
        f"| Identity Mismatches: {summary['model_identity_mismatches']} "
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
        f"Separated Failures -> Model Mistakes: {rel['model_mistakes']} | API Failures: {rel['api_failures']} "
        f"| Quarantined: {summary['quarantined_count']}"
    )
    click.echo(f"Avg Latency: {summary['avg_latency_ms']} ms | Tokens: {summary['total_token_usage']}")

    if summary["api_failure_analysis"]:
        click.echo("\nAPI / Infrastructure Failures:")
        for reason, cnt in summary["api_failure_analysis"].items():
            click.echo(f"  - {reason}: {cnt}")
    if summary["model_mistake_analysis"]:
        click.echo("\nModel Reasoning / Format Mistakes:")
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
@click.option("--model", default="simulated-vision-baseline", show_default=True)
@click.option("--live", is_flag=True, help="Use live API instead of dry-run statistical validation.")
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
        f"\n=== Multi-Seed Statistical Report ({summary['total_tasks_evaluated']} tasks across {len(seed_list)} seeds) ===",
        fg="cyan",
        bold=True,
    )
    click.echo(
        f"Mean Accuracy: {summary['mean_accuracy_pct']}% ± {summary['std_dev_across_seeds_pct']}% SD "
        f"| Pooled 95% CI: [{ci[0]}%, {ci[1]}%]"
    )
    click.secho(f"\n[OK] Multi-seed statistical report saved to '{report}'.", fg="green")


@cli.command()
@click.option("--manifest", default="generated_tasks/manifest.json", show_default=True)
@click.option(
    "--models",
    default="gemini-3.5-flash-lite,openrouter/free,groq/qwen/qwen3.8-27b",
    show_default=True,
    help="Comma-separated list of models across Google Gemini, OpenRouter, and Groq Cloud.",
)
@click.option("--output", default="generated_tasks/model_comparison.json", show_default=True)
@click.option("--timeout", "timeout_sec", default=30.0, show_default=True)
@click.option("--max-retries", default=3, show_default=True)
@click.option("--dry-run", is_flag=True, help="Run cross-family comparison in offline simulation mode.")
def compare(manifest, models, output, timeout_sec, max_retries, dry_run):
    """Benchmark Google Gemini, OpenRouter, and Groq Cloud frontier vision models on identical inputs."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    summary = compare_models(
        manifest_path=manifest,
        models=model_list,
        comparison_path=output,
        dry_run=dry_run,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    click.secho("\n=== Cross-Model Frontier Benchmark Comparison ===", fg="cyan", bold=True)
    for row in summary["models_compared"]:
        ci = row["end_to_end_ci_95_pct"]
        click.echo(
            f"  - [{row['provider']}] {row['model_requested']} (returned: {', '.join(row['models_returned_by_api']) or 'None'}): "
            f"{row['end_to_end_accuracy_pct']}% ({row['passed']}, 95% CI [{ci[0]}%, {ci[1]}%]) "
            f"| Mistakes: {row['model_mistakes']} | API Errors: {row['api_failures']}"
        )
    click.secho(f"\n[OK] Comparison matrix saved to '{output}'.", fg="green")


@cli.command("run-all")
@click.option("--count", default=9, show_default=True)
@click.option("--difficulty", type=click.Choice(["easy", "medium", "hard"]), default="hard", show_default=True)
@click.option("--model", default="gemini-3.5-flash-lite", show_default=True)
@click.option(
    "--provider",
    type=click.Choice(["auto", "gemini", "openrouter", "groq"]),
    default="auto",
    show_default=True,
)
@click.option("--dry-run", is_flag=True, help="Use offline simulator instead of live API.")
@click.pass_context
def run_all(ctx, count, difficulty, model, provider, dry_run):
    """End-to-end pipeline: Generate tasks + Validate visually + Evaluate AI + Save report."""
    ctx.invoke(generate, count=count, difficulty=difficulty)
    ctx.invoke(validate_cmd)
    ctx.invoke(evaluate, model=model, provider=provider, dry_run=dry_run)


if __name__ == "__main__":
    cli()