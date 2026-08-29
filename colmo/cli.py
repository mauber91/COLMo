"""COLMo command-line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from colmo.doctor import run_diagnostics
from colmo.phase1 import run_phase1_demo
from colmo.phase2 import run_phase2_smoke
from colmo.v0_pilot import render_v0_pilot_report, run_v0_pilot

app = typer.Typer(no_args_is_help=True, help="COLMo experimental harness")


@app.callback()
def main() -> None:
    """Run reproducible COLMo experiments."""


@app.command("phase1-demo")
def phase1_demo(
    config: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/experiments/phase1-five-task.yaml"
    ),
    pricing: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/pricing/phase1.yaml"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("experiments/phase1-five-task"),
    report: Annotated[Path, typer.Option()] = Path("reports/phase1_baseline_comparison.md"),
) -> None:
    """Run the deterministic five-task cloud/local baseline comparison."""
    artifact = run_phase1_demo(
        config_path=config,
        pricing_path=pricing,
        output_dir=output_dir,
        report_path=report,
    )
    typer.echo(
        f"Wrote {len(artifact['per_task'])} paired rows to {output_dir} and {report}"
    )


@app.command("phase2-smoke", hidden=True)
@app.command("phase2-run")
def phase2_run(
    config: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/experiments/phase2-gx10-smoke.yaml"
    ),
    pricing: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/pricing/phase1.yaml"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("experiments/phase2-gx10-smoke"),
    report: Annotated[Path, typer.Option()] = Path("reports/phase2_gx10_smoke.md"),
    resume: Annotated[
        bool,
        typer.Option(help="Reuse provenance-matched system/task checkpoints."),
    ] = False,
) -> None:
    """Run a paired configured-cloud/real-local Phase 2 experiment."""
    artifact = run_phase2_smoke(
        config_path=config,
        pricing_path=pricing,
        output_dir=output_dir,
        report_path=report,
        resume=resume,
    )
    typer.echo(
        f"Wrote {len(artifact['per_task'])} paired rows to {output_dir} and {report}"
    )


@app.command("v0-pilot")
def v0_pilot(
    config: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/experiments/v0-domain-b-pilot.yaml"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("experiments/v0-domain-b-pilot"),
    report: Annotated[Path, typer.Option()] = Path("reports/v0_domain_b_pilot.md"),
    dry_run: Annotated[
        bool,
        typer.Option(help="Use adapter dry-run mocks instead of live model calls."),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(help="Optional cap on examples (default: configured pilot_size)."),
    ] = None,
    systems: Annotated[
        list[str] | None,
        typer.Option(help="Subset of legacy systems to run."),
    ] = None,
) -> None:
    """Run the Week-2 Domain B pilot across legacy orchestration systems."""
    artifact = run_v0_pilot(
        config_path=config,
        output_dir=output_dir,
        systems=systems,
        dry_run=dry_run,
        limit=limit,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_v0_pilot_report(artifact), encoding="utf-8")
    typer.echo(
        f"Wrote pilot summary for {artifact['pilot_size']} examples to "
        f"{output_dir / 'results.json'} and {report}"
    )


@app.command("doctor")
def doctor(
    config: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/experiments/phase1-five-task.yaml"
    ),
    pricing: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/pricing/phase1.yaml"
    ),
    online: Annotated[
        bool,
        typer.Option(help="Also query local.base_url and verify the configured model alias."),
    ] = False,
) -> None:
    """Validate data, prompts, pricing, and optionally the local endpoint."""
    checks = run_diagnostics(config, pricing, online=online)
    for check in checks:
        typer.echo(f"{'PASS' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    if not all(check.passed for check in checks):
        raise typer.Exit(code=1)
