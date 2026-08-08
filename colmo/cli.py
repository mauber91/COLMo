"""COLMo command-line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from colmo.doctor import run_diagnostics
from colmo.phase1 import run_phase1_demo
from colmo.phase2 import run_phase2_smoke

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
    """Run a paired deterministic-cloud/real-local Phase 2 experiment."""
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
