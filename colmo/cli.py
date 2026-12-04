"""COLMo command-line interface: product harness + reproducible research runner."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated, Literal, cast

import typer
import uvicorn
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

from colmo.doctor import run_diagnostics
from colmo.phase1 import run_phase1_demo
from colmo.phase2 import run_phase2_smoke
from colmo.product.config import (
    DEFAULT_CONFIG_PATH,
    CloudEndpointConfig,
    HarnessConfig,
    LocalEndpointConfig,
    demo_harness_config,
    load_harness_config,
    resolve_config_path,
    save_harness_config,
)
from colmo.product.harness import COLMoHarness, ExecutionMode
from colmo.product.ingestion import get_sample_workspaces
from colmo.product.providers import (
    CLOUD_MODEL_PRESETS,
    check_cloud_credentials,
    probe_local_runtimes,
)
from colmo.product.store import HarnessRunResult, RunStore
from colmo.schemas import Document, ExecutionTier
from colmo.server.app import create_app
from colmo.systems.adaptive_colmo import OrchestrationEvent
from colmo.v0_pilot import render_v0_pilot_report, run_v0_pilot

app = typer.Typer(
    no_args_is_help=True,
    help="COLMo — Cloud-Orchestrated Local Model Harness",
)
console = Console()


@app.callback()
def main() -> None:
    """Use SOTA cloud models to orchestrate local small models."""


# ---------------------------------------------------------------------------
# Product Commands: init, run, serve, status, history
# ---------------------------------------------------------------------------


@app.command("init")
def init_cmd(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Config output path (default: ~/.colmo/config.yaml)."),
    ] = None,
    demo: Annotated[
        bool,
        typer.Option("--demo", help="Write an offline interactive demo configuration."),
    ] = False,
    cloud_provider: Annotated[
        str | None,
        typer.Option(help="Cloud supervisor provider: demo, anthropic, openai, openai_compatible."),
    ] = None,
    cloud_model: Annotated[
        str | None,
        typer.Option(help="Cloud supervisor model ID."),
    ] = None,
    local_url: Annotated[
        str | None,
        typer.Option(help="Local OpenAI-compatible base URL (e.g. http://localhost:11434/v1)."),
    ] = None,
    local_model: Annotated[
        str | None,
        typer.Option(help="Local worker model ID."),
    ] = None,
) -> None:
    """Detect local model servers and cloud credentials, then initialize COLMo config."""
    target = output or DEFAULT_CONFIG_PATH

    if demo:
        cfg = demo_harness_config()
        saved = save_harness_config(cfg, target)
        console.print(f"[green]Initialized demo configuration at[/green] [bold]{saved}[/bold]")
        console.print("Start COLMo Studio with: [cyan]colmo serve --demo[/cyan]")
        return

    probes = asyncio.run(probe_local_runtimes(extra_base_url=local_url))
    creds = check_cloud_credentials()

    # Auto-pick best detected local runtime unless explicitly provided
    detected_local = next((p for p in probes if p.reachable and p.models), None)
    reachable_empty = next((p for p in probes if p.reachable), None)

    if local_url and local_model:
        local_cfg = LocalEndpointConfig(
            provider="openai_compatible",
            runtime="custom",
            model=local_model,
            base_url=local_url,
            gpu_hour_cost=0.50,
        )
    elif detected_local is not None:
        local_cfg = LocalEndpointConfig(
            provider="openai_compatible",
            runtime=cast(
                Literal["demo", "ollama", "lmstudio", "vllm", "mlx", "custom"],
                detected_local.runtime
                if detected_local.runtime in {"ollama", "lmstudio", "vllm", "mlx"}
                else "custom",
            ),
            model=local_model or detected_local.models[0],
            base_url=local_url or detected_local.base_url,
            gpu_hour_cost=0.50,
        )
    elif reachable_empty is not None and local_model:
        local_cfg = LocalEndpointConfig(
            provider="openai_compatible",
            runtime="custom",
            model=local_model,
            base_url=local_url or reachable_empty.base_url,
            gpu_hour_cost=0.50,
        )
    else:
        local_cfg = demo_harness_config().local

    # Auto-pick configured cloud credential unless explicitly provided
    if cloud_provider:
        preset = next((p for p in CLOUD_MODEL_PRESETS if p.provider == cloud_provider), None)
        cloud_cfg = CloudEndpointConfig(
            provider=cast(
                Literal["demo", "openai", "anthropic", "openai_compatible"],
                cloud_provider,
            ),
            model=cloud_model or (preset.id if preset else "gpt-4.1"),
            api_key_env=preset.api_key_env if preset else "OPENAI_API_KEY",
            base_url=preset.base_url if preset else None,
            input_cost_per_1m=preset.input_cost_per_1m if preset else 3.0,
            output_cost_per_1m=preset.output_cost_per_1m if preset else 15.0,
            cached_input_cost_per_1m=preset.cached_input_cost_per_1m if preset else 0.3,
        )
    else:
        active_cred = next((c for c in creds if c.configured), None)
        if active_cred is not None:
            preset = next(
                (p for p in CLOUD_MODEL_PRESETS if p.provider == active_cred.provider),
                None,
            )
            cloud_cfg = CloudEndpointConfig(
                provider=cast(
                    Literal["demo", "openai", "anthropic", "openai_compatible"],
                    active_cred.provider,
                ),
                model=cloud_model or (preset.id if preset else "gpt-4.1"),
                api_key_env=active_cred.api_key_env,
                base_url=preset.base_url if preset else None,
                input_cost_per_1m=preset.input_cost_per_1m if preset else 3.0,
                output_cost_per_1m=preset.output_cost_per_1m if preset else 15.0,
                cached_input_cost_per_1m=preset.cached_input_cost_per_1m if preset else 0.3,
            )
        else:
            cloud_cfg = demo_harness_config().cloud

    cfg = HarnessConfig(cloud=cloud_cfg, local=local_cfg)
    saved = save_harness_config(cfg, target)

    table = Table(title=f"COLMo Configuration Saved ({saved})")
    table.add_column("Role", style="bold")
    table.add_column("Provider")
    table.add_column("Model", style="cyan")
    table.add_column("Endpoint / Key")
    table.add_row(
        "Cloud Supervisor",
        cfg.cloud.provider,
        cfg.cloud.model,
        cfg.cloud.api_key_env if cfg.cloud.provider != "demo" else "offline demo",
    )
    table.add_row(
        "Local Worker",
        f"{cfg.local.provider} ({cfg.local.runtime})",
        cfg.local.model,
        cfg.local.base_url if cfg.local.provider != "demo" else "offline demo",
    )
    console.print(table)
    console.print(
        "\nNext steps:\n"
        "  • Launch COLMo Studio + OpenAI Gateway: [cyan]colmo serve[/cyan]\n"
        "  • Run a quick test from CLI:            [cyan]colmo run --sample incident-postmortem[/cyan]"
    )


def _render_result_rich(result: HarnessRunResult) -> None:
    econ = result.economics
    console.print()
    console.print(
        Panel(
            result.answer or f"[red]{result.error}[/red]",
            title=f"[bold]Answer[/bold] ({result.mode} · {result.run_id})",
            border_style="green" if not result.error else "red",
        )
    )

    if result.citations:
        cit_table = Table(title=f"Verified Source Citations ({len(result.citations)})")
        cit_table.add_column("Document", style="cyan")
        cit_table.add_column("Chunk", style="dim")
        cit_table.add_column("Verbatim Evidence")
        for cit in result.citations:
            cit_table.add_row(
                cit.document_id,
                cit.chunk_id or "—",
                (cit.evidence_text or "")[:140],
            )
        console.print(cit_table)

    econ_table = Table(title="Orchestration Economics")
    econ_table.add_column("Metric", style="bold")
    econ_table.add_column("Value", justify="right")
    econ_table.add_row("Actual Total Cost", f"${econ.total_cost_usd:.6f}")
    econ_table.add_row("Est. Cloud-Only Cost", f"${econ.estimated_cloud_only_cost_usd:.6f}")
    econ_table.add_row(
        "Estimated Savings",
        f"[green]{econ.estimated_savings_pct:.1f}% (${econ.estimated_savings_usd:.6f})[/green]",
    )
    econ_table.add_row("Cloud Tokens Offloaded", f"{econ.cloud_tokens_offloaded_pct:.1f}%")
    econ_table.add_row(
        "Tokens (Cloud / Local)",
        f"{econ.cloud_input_tokens + econ.cloud_output_tokens:,} / "
        f"{econ.local_input_tokens + econ.local_output_tokens:,}",
    )
    econ_table.add_row(
        "Interventions",
        f"{econ.escalations} escalation(s), {econ.retries} retry(s), {econ.semantic_verifications} semantic check(s)",
    )
    econ_table.add_row("Full-Doc Bytes Sent to Cloud", f"{econ.cloud_full_source_bytes_sent} B")
    econ_table.add_row("End-to-End Latency", f"{econ.total_latency_ms:.0f} ms")
    console.print(econ_table)


@app.command("run")
def run_cmd(
    question: Annotated[
        str | None,
        typer.Argument(help="Question or task instruction (optional when using --sample)."),
    ] = None,
    file: Annotated[
        list[Path] | None,
        typer.Option("--file", "-f", help="Input file or directory path (repeatable)."),
    ] = None,
    text: Annotated[
        list[str] | None,
        typer.Option("--text", "-t", help="Inline document text (repeatable)."),
    ] = None,
    sample: Annotated[
        str | None,
        typer.Option(
            "--sample",
            help="Use a built-in workspace: incident-postmortem, finops-llm-migration, architecture-rfc.",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", "-m", help="Orchestration mode: adaptive, static, local_only, cloud_only."),
    ] = "adaptive",
    compare: Annotated[
        bool,
        typer.Option("--compare", help="Compare adaptive, local_only, and cloud_only side-by-side."),
    ] = False,
    demo: Annotated[
        bool,
        typer.Option("--demo", help="Force offline interactive demo models."),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to COLMo YAML config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output."),
    ] = False,
) -> None:
    """Execute a cloud-orchestrated local model task from the terminal."""
    if mode not in {"adaptive", "static", "local_only", "cloud_only"}:
        console.print(f"[red]Unsupported mode {mode!r}. Use adaptive, static, local_only, or cloud_only.[/red]")
        raise typer.Exit(code=2)

    docs: list[Document] = []
    if sample:
        workspaces = {s["id"]: s for s in get_sample_workspaces()}
        if sample not in workspaces:
            console.print(
                f"[red]Unknown sample {sample!r}. Available: {', '.join(workspaces)}[/red]"
            )
            raise typer.Exit(code=2)
        ws = workspaces[sample]
        if not question:
            question = str(ws["question"])
        docs = [
            Document(
                document_id=str(d["document_id"]),
                title=str(d["title"]),
                text=str(d["text"]),
            )
            for d in ws["documents"]
        ]

    if not question:
        console.print("[red]Provide a question argument or pass --sample <workspace>.[/red]")
        raise typer.Exit(code=2)

    if not docs and not file and not text:
        if not sys.stdin.isatty():
            stdin_text = sys.stdin.read().strip()
            if stdin_text:
                text = [stdin_text]
        if not text:
            console.print(
                "[red]Provide source input via --file, --text, stdin, or --sample.[/red]"
            )
            raise typer.Exit(code=2)

    harness = (
        COLMoHarness.demo()
        if demo
        else COLMoHarness.from_config(config)
    )

    if compare:
        results = asyncio.run(
            harness.compare(
                question,
                documents=docs or None,
                files=file,
                texts=text,
            )
        )
        if as_json:
            typer.echo(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
            return
        table = Table(title="Side-by-Side Mode Comparison")
        table.add_column("Mode", style="bold")
        table.add_column("Cost", justify="right")
        table.add_column("Savings", justify="right", style="green")
        table.add_column("Cloud Offload", justify="right")
        table.add_column("Latency", justify="right")
        table.add_column("Escalations", justify="right")
        table.add_column("Citations", justify="right")
        for r in results:
            e = r.economics
            table.add_row(
                r.mode,
                f"${e.total_cost_usd:.6f}",
                f"{e.estimated_savings_pct:.1f}%",
                f"{e.cloud_tokens_offloaded_pct:.1f}%",
                f"{e.total_latency_ms:.0f} ms",
                str(e.escalations),
                str(len(r.citations)),
            )
        console.print(table)
        return

    def on_event(ev: OrchestrationEvent) -> None:
        if as_json:
            return
        color = (
            "blue"
            if ev.tier is ExecutionTier.CLOUD
            else "green"
            if ev.tier is ExecutionTier.LOCAL
            else "yellow"
        )
        console.print(
            f"[dim]{ev.elapsed_ms:6.0f}ms[/dim] [{color}]\\[{ev.tier.value.upper()}:{ev.stage}][/{color}] {rich_escape(ev.message)}"
        )

    result = harness.run_sync(
        question,
        documents=docs or None,
        files=file,
        texts=text,
        mode=cast(ExecutionMode, mode),
        on_event=on_event,
    )
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return
    _render_result_rich(result)


@app.command("serve")
def serve_cmd(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind port.")] = 8420,
    demo: Annotated[
        bool,
        typer.Option("--demo", help="Launch in offline interactive demo mode."),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to COLMo YAML config."),
    ] = None,
) -> None:
    """Start COLMo Studio Web UI, REST API, and OpenAI-compatible hybrid gateway."""
    fastapi_app = create_app(config_path=config, demo=demo)
    console.print(
        Panel(
            f"[bold green]COLMo Studio[/bold green]      http://{host}:{port}\n"
            f"[bold cyan]OpenAI Gateway[/bold cyan]    http://{host}:{port}/v1/chat/completions\n"
            f"[bold]API Docs[/bold]          http://{host}:{port}/docs",
            title="COLMo Harness Server",
            border_style="cyan",
        )
    )
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command("status")
def status_cmd(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to COLMo YAML config."),
    ] = None,
) -> None:
    """Show active configuration, probe local runtimes, check cloud keys, and print stats."""
    cfg_path = resolve_config_path(config)
    cfg = load_harness_config(config)
    probes = asyncio.run(probe_local_runtimes(extra_base_url=cfg.local.base_url))
    creds = check_cloud_credentials()
    stats = RunStore(cfg.db_path).get_analytics()

    console.print(f"[bold]Config:[/bold] {cfg_path} ({'exists' if cfg_path.exists() else 'default demo'})")
    console.print(f"[bold]Cloud Supervisor:[/bold] {cfg.cloud.provider} / {cfg.cloud.model}")
    console.print(f"[bold]Local Worker:[/bold]     {cfg.local.provider} ({cfg.local.runtime}) / {cfg.local.model}")

    rt_table = Table(title="Local Model Runtimes")
    rt_table.add_column("Runtime")
    rt_table.add_column("Base URL", style="dim")
    rt_table.add_column("Status")
    rt_table.add_column("Detected Models")
    for p in probes:
        rt_table.add_row(
            p.label,
            p.base_url,
            f"[green]ONLINE ({p.latency_ms}ms)[/green]" if p.reachable else "[dim]offline[/dim]",
            ", ".join(p.models[:5]) or "—",
        )
    console.print(rt_table)

    cred_line = "  ".join(
        f"[green]{c.api_key_env}=SET[/green]" if c.configured else f"[dim]{c.api_key_env}=unset[/dim]"
        for c in creds
    )
    console.print(f"[bold]Cloud Credentials:[/bold] {cred_line}")
    console.print(
        f"[bold]Persisted Runs:[/bold] {stats['total_runs']} runs · "
        f"avg savings {stats['avg_savings_pct']:.1f}% (${stats['total_savings_usd']:.5f} total) · "
        f"avg cloud offload {stats['avg_cloud_offload_pct']:.1f}%"
    )


@app.command("history")
def history_cmd(
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max runs to display.")] = 15,
    mode: Annotated[str | None, typer.Option("--mode", help="Filter by execution mode.")] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to COLMo YAML config."),
    ] = None,
) -> None:
    """List recent persisted orchestration runs from the local SQLite store."""
    cfg = load_harness_config(config)
    runs = RunStore(cfg.db_path).list_runs(limit=limit, mode=mode)
    if not runs:
        console.print("[dim]No runs persisted yet. Try `colmo run --demo --sample incident-postmortem`.[/dim]")
        return

    table = Table(title=f"Recent COLMo Runs ({len(runs)})")
    table.add_column("Run ID", style="dim", no_wrap=True)
    table.add_column("Mode", style="cyan", no_wrap=True)
    table.add_column("Question")
    table.add_column("Cost", justify="right")
    table.add_column("Savings", justify="right", style="green")
    table.add_column("Esc", justify="right")
    table.add_column("Latency", justify="right")
    for r in runs:
        table.add_row(
            r.run_id,
            r.mode,
            r.question[:48] + ("…" if len(r.question) > 48 else ""),
            f"${r.total_cost_usd:.5f}",
            f"{r.estimated_savings_pct:.1f}%",
            str(r.escalations),
            f"{r.total_latency_ms:.0f}ms",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Reproducible Research Harness Commands (preserved unchanged)
# ---------------------------------------------------------------------------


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
