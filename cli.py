import click
from generator import generate_dataset
from evaluator import evaluate_dataset


@click.group()
def cli():
    """Visual Task Factory CLI: Generate synthetic visual tasks & verify multimodal AI."""
    pass


@cli.command()
@click.option("--count", default=9, show_default=True, help="Number of visual tasks to generate.")
@click.option("--difficulty", type=click.Choice(["easy", "medium", "hard"]), default="medium", show_default=True)
@click.option("--output-dir", default="generated_tasks", show_default=True)
@click.option("--seed", default=42, show_default=True)
def generate(count, difficulty, output_dir, seed):
    """Generate synthetic images and verified ground-truth manifest."""
    tasks = generate_dataset(count=count, difficulty=difficulty, output_dir=output_dir, seed=seed)
    click.secho(f"[OK] Generated {len(tasks)} '{difficulty}' tasks in '{output_dir}/'.", fg="green")


@cli.command()
@click.option("--manifest", default="generated_tasks/manifest.json", show_default=True)
@click.option("--report", default="generated_tasks/eval_report.json", show_default=True)
@click.option("--model", default="gemini-3.8-flash", show_default=True)
@click.option("--dry-run", is_flag=True, help="Run offline baseline simulator without calling live API.")
def evaluate(manifest, report, model, dry_run):
    """Evaluate a multimodal AI model against generated visual tasks."""
    summary = evaluate_dataset(manifest_path=manifest, report_path=report, model_name=model, dry_run=dry_run)
    click.secho(f"\n=== Evaluation Report ({summary['model_evaluated']}) ===", fg="cyan", bold=True)
    click.echo(f"Overall Accuracy: {summary['overall_accuracy_pct']}% ({summary['passed_tasks']}/{summary['total_tasks']})")
    click.echo("\nAccuracy by Task Type:")
    for t_type, stats in summary["accuracy_by_task_type"].items():
        click.echo(f"  - {t_type}: {stats['accuracy_pct']}% ({stats['passed']}/{stats['total']})")
    if summary["failure_mode_analysis"]:
        click.echo("\nFailure Mode Breakdown:")
        for reason, cnt in summary["failure_mode_analysis"].items():
            click.echo(f"  - {reason}: {cnt}")
    click.secho(f"\n[OK] Full report saved to '{report}'.", fg="green")


@cli.command("run-all")
@click.option("--count", default=9, show_default=True)
@click.option("--difficulty", type=click.Choice(["easy", "medium", "hard"]), default="hard", show_default=True)
@click.option("--model", default="gemini-3.8-flash", show_default=True)
@click.option("--dry-run", is_flag=True, help="Use offline simulator instead of live Gemini API.")
@click.pass_context
def run_all(ctx, count, difficulty, model, dry_run):
    """End-to-end pipeline: Generate tasks + Evaluate AI + Save report."""
    ctx.invoke(generate, count=count, difficulty=difficulty)
    ctx.invoke(evaluate, model=model, dry_run=dry_run)


if __name__ == "__main__":
    cli()