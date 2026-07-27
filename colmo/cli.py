"""COLMo command-line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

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


@app.command("phase2-smoke")
def phase2_smoke(
    config: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/experiments/phase2-gx10-smoke.yaml"
    ),
    pricing: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "configs/pricing/phase1.yaml"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("experiments/phase2-gx10-smoke"),
    report: Annotated[Path, typer.Option()] = Path("reports/phase2_gx10_smoke.md"),
) -> None:
    """Run deterministic cloud supervision with the real GX10 local worker."""
    artifact = run_phase2_smoke(
        config_path=config,
        pricing_path=pricing,
        output_dir=output_dir,
        report_path=report,
    )
    typer.echo(
        f"Wrote {len(artifact['per_task'])} paired rows to {output_dir} and {report}"
    )
