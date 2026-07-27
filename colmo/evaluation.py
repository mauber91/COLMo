"""Small, dependency-light evaluation and Markdown reporting utilities."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import mean
from typing import Any

from colmo.metrics import (
    cloud_token_reduction,
    cost_per_success,
    cost_reduction,
    quality_retention,
)


def summarize_baselines(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Macro-average paired task rows and retain separate cloud/local accounting."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["system"])].append(row)

    summaries: dict[str, dict[str, Any]] = {}
    for system in sorted(grouped):
        system_rows = grouped[system]
        successes = sum(float(row["em"]) == 1.0 for row in system_rows)
        total_cost = sum(float(row["total_cost_usd"]) for row in system_rows)
        summaries[system] = {
            "n": len(system_rows),
            "mean_f1": mean(float(row["f1"]) for row in system_rows),
            "mean_em": mean(float(row["em"]) for row in system_rows),
            "successful_tasks": successes,
            "cloud_input_tokens": sum(int(row["cloud_input_tokens"]) for row in system_rows),
            "cloud_output_tokens": sum(int(row["cloud_output_tokens"]) for row in system_rows),
            "cloud_cached_input_tokens": sum(
                int(row.get("cloud_cached_input_tokens", 0)) for row in system_rows
            ),
            "local_input_tokens": sum(int(row["local_input_tokens"]) for row in system_rows),
            "local_output_tokens": sum(int(row["local_output_tokens"]) for row in system_rows),
            "cloud_cost_usd": sum(float(row["cloud_cost_usd"]) for row in system_rows),
            "local_cost_usd": sum(float(row["local_cost_usd"]) for row in system_rows),
            "total_cost_usd": total_cost,
            "cost_per_success_usd": cost_per_success(total_cost, successes),
            "nominal_latency_ms": sum(float(row["nominal_latency_ms"]) for row in system_rows),
            "errors": sum(bool(row.get("error")) for row in system_rows),
        }

    cloud = summaries.get("cloud-only")
    if cloud:
        cloud_tokens = cloud["cloud_input_tokens"] + cloud["cloud_output_tokens"]
        for system, summary in summaries.items():
            if system == "cloud-only":
                summary.update(
                    quality_retention=1.0,
                    cost_reduction=0.0,
                    cloud_token_reduction=0.0,
                )
                continue
            summary["quality_retention"] = quality_retention(
                summary["mean_f1"], cloud["mean_f1"]
            )
            summary["cost_reduction"] = cost_reduction(
                summary["total_cost_usd"], cloud["total_cost_usd"]
            )
            summary["cloud_token_reduction"] = cloud_token_reduction(
                summary["cloud_input_tokens"] + summary["cloud_output_tokens"],
                cloud_tokens,
            )
    return summaries


def render_baseline_report(
    summaries: Mapping[str, Mapping[str, Any]],
    *,
    task_count: int,
    fixture_sha256: str,
    config_sha256: str,
    pricing_sha256: str,
    pricing_version: str,
    command: str,
) -> str:
    """Render a stable Phase 1 report; values are deterministic mock measurements."""
    lines = [
        "# Phase 1 deterministic baseline comparison",
        "",
        "> This is a harness-validation experiment using scripted mock models, not evidence about model quality.",
        "",
        "## Protocol",
        "",
        f"- Paired tasks: {task_count}",
        "- Systems: cloud-only and local-only",
        "- Success rule: normalized exact match",
        "- Token counts: deterministic whitespace-token proxy reported by the mock adapters",
        "- Cloud cost: configured token price; local cost: configured GPU-runtime scenario",
        f"- Fixture SHA-256: `{fixture_sha256}`",
        f"- Config SHA-256: `{config_sha256}`",
        f"- Pricing: `{pricing_version}` (`{pricing_sha256}`)",
        f"- Reproduce: `{command}`",
        "",
        "## Results",
        "",
        "| System | N | F1 | EM | Cloud in/cached/out | Local in/out | Cloud cost | Local cost | Total cost | Cost/success | Nominal latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("cloud-only", "local-only"):
        summary = summaries[name]
        cost_per = summary["cost_per_success_usd"]
        cost_per_text = "∞" if cost_per == float("inf") else f"${cost_per:.6f}"
        lines.append(
            f"| {name} | {summary['n']} | {summary['mean_f1']:.3f} | "
            f"{summary['mean_em']:.3f} | {summary['cloud_input_tokens']}/"
            f"{summary['cloud_cached_input_tokens']}/"
            f"{summary['cloud_output_tokens']} | {summary['local_input_tokens']}/"
            f"{summary['local_output_tokens']} | ${summary['cloud_cost_usd']:.6f} | "
            f"${summary['local_cost_usd']:.6f} | ${summary['total_cost_usd']:.6f} | "
            f"{cost_per_text} | {summary['nominal_latency_ms']:.1f} ms |"
        )

    local = summaries["local-only"]
    lines.extend(
        [
            "",
            "## Paired comparison",
            "",
            f"- Local quality retention: {local['quality_retention']:.1%}",
            f"- Local total-cost reduction: {local['cost_reduction']:.1%}",
            f"- Local cloud-token reduction: {local['cloud_token_reduction']:.1%}",
            "",
            "The scripted local model intentionally misses two tasks, so the report exercises quality-loss and cost-per-success calculations. These numbers must not be cited as QASPER or live-model results.",
            "",
            "## Limitations",
            "",
            "Mock tokenization, latency, and responses are synthetic. The experiment validates orchestration, accounting, grading, and report generation only. Live conclusions require the versioned QASPER split, real model endpoints, repeated trials, and uncertainty estimates described in the evaluation protocol.",
            "",
        ]
    )
    return "\n".join(lines)
