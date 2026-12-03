import click
from generator import generate_dataset, generate_stratified_dataset
from evaluator import evaluate_dataset, evaluate_multiseed, compare_models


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
@click.option("--dry-run", is_flag=True, help="Run offline baseline simulator without calling live API.")
def evaluate(manifest, report, model, provider, dry_run):
    """Evaluate a multimodal AI model against generated visual tasks with 95% confidence intervals."""
    summary = evaluate_dataset(
        manifest_path=manifest, report_path=report, model_name=model, provider=provider, dry_run=dry_run
    )
    ci = summary["overall_ci_95_pct"]
    click.secho(
        f"\n=== Evaluation Report ({summary['provider']} / {summary['model_evaluated']} | {summary['sample_tier']}) ===",
        fg="cyan",
        bold=True,
    )
    click.echo(f"Returned API Model(s): {', '.join(summary['models_returned_by_api'])}")
    click.echo(
        f"Overall Accuracy: {summary['overall_accuracy_pct']}% ({summary['passed_tasks']}/{summary['total_tasks']}) "
        f"| 95% CI: [{ci[0]}%, {ci[1]}%]"
    )
    click.echo(f"Avg Latency: {summary['avg_latency_ms']} ms | Tokens: {summary['total_token_usage']}")
    click.echo("\nAccuracy by Task Type:")
    for t_type, stats in summary["accuracy_by_task_type"].items():
        t_ci = stats["ci_95_pct"]
        click.echo(f"  - {t_type}: {stats['accuracy_pct']}% ({stats['passed']}/{stats['total']}) | 95% CI: [{t_ci[0]}%, {t_ci[1]}%]")
    click.echo("\nAccuracy by Difficulty:")
    for diff, stats in summary["accuracy_by_difficulty"].items():
        d_ci = stats["ci_95_pct"]
        click.echo(f"  - {diff}: {stats['accuracy_pct']}% ({stats['passed']}/{stats['total']}) | 95% CI: [{d_ci[0]}%, {d_ci[1]}%]")
    if summary["failure_mode_analysis"]:
        click.echo("\nObjective Failure Breakdown:")
        for reason, cnt in summary["failure_mode_analysis"].items():
            click.echo(f"  - {reason}: {cnt}")
    click.secho(f"\n[OK] Full report saved to '{report}'.", fg="green")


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
    click.echo("\nPooled Accuracy by Task Type:")
    for t_type, st in summary["by_task_type"].items():
        t_ci = st["pooled_ci_95_pct"]
        click.echo(
            f"  - {t_type} (n={st['total_tasks']}): {st['mean_accuracy_pct']}% ± {st['std_dev_pct']}% "
            f"| 95% CI: [{t_ci[0]}%, {t_ci[1]}%]"
        )
    click.echo("\nPooled Accuracy by Difficulty:")
    for diff, st in summary["by_difficulty"].items():
        d_ci = st["pooled_ci_95_pct"]
        click.echo(
            f"  - {diff} (n={st['total_tasks']}): {st['mean_accuracy_pct']}% ± {st['std_dev_pct']}% "
            f"| 95% CI: [{d_ci[0]}%, {d_ci[1]}%]"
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
@click.option("--dry-run", is_flag=True, help="Run cross-family comparison in offline simulation mode.")
def compare(manifest, models, output, dry_run):
    """Benchmark Google Gemini, OpenRouter, and Groq Cloud frontier vision models on identical inputs."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    summary = compare_models(manifest_path=manifest, models=model_list, comparison_path=output, dry_run=dry_run)
    click.secho("\n=== Cross-Model Frontier Benchmark Comparison ===", fg="cyan", bold=True)
    for row in summary["models_compared"]:
        ci = row["overall_ci_95_pct"]
        click.echo(
            f"  - [{row['provider']}] {row['model_requested']} (returned: {', '.join(row['models_returned_by_api'])}): "
            f"{row['overall_accuracy_pct']}% ({row['passed']}, 95% CI [{ci[0]}%, {ci[1]}%]) | {row['avg_latency_ms']} ms"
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
    """End-to-end pipeline: Generate tasks + Evaluate AI + Save report."""
    ctx.invoke(generate, count=count, difficulty=difficulty)
    ctx.invoke(evaluate, model=model, provider=provider, dry_run=dry_run)


if __name__ == "__main__":
    cli()