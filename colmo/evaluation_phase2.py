"""Paired, failure-inclusive evaluation helpers for the Phase 2 pilot.

The module consumes one mapping per ``(task_id, system)``.  It intentionally
does not read traces or call models: callers can use it for both an OpenAI-
compatible local-endpoint smoke run and a deterministic cloud control.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import mean
from typing import Any

from colmo.metrics import (
    cloud_token_reduction,
    cost_per_success,
    cost_reduction,
    pareto_frontier,
    quality_retention,
)

SYSTEM_ORDER = ("cloud-only", "local-only", "static-colmo")
REQUIRED_SYSTEMS = frozenset(SYSTEM_ORDER)


def citation_is_valid(
    citation: Mapping[str, Any],
    evidence: Iterable[Mapping[str, Any]],
) -> bool:
    """Check that a citation resolves to a supplied source evidence span.

    A document ID must match.  If both sides specify a chunk ID, it must also
    match; a cited text, when supplied, must occur in the retained evidence.
    This is deliberately deterministic and does not make semantic claims.
    """
    document_id = citation.get("document_id")
    if not document_id:
        return False
    cited_chunk = citation.get("chunk_id")
    cited_text = str(citation.get("evidence_text") or "").strip()
    for span in evidence:
        if span.get("document_id") != document_id:
            continue
        span_chunk = span.get("chunk_id")
        if cited_chunk and span_chunk and cited_chunk != span_chunk:
            continue
        span_text = str(span.get("text") or span.get("evidence_text") or "")
        if cited_text and cited_text not in span_text:
            continue
        return True
    return False


def evaluate_phase2(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate paired cloud/local/static-COLMo pilot rows.

    Required per-row fields are ``task_id``, ``system``, ``f1``, ``em``,
    ``total_cost_usd``, ``cloud_input_tokens``, and ``cloud_output_tokens``.
    Optional validity counts are ``valid_citations``, ``citation_count``,
    ``supported_claims``, and ``claim_count``.  Optional delegation counts are
    ``delegated_subtasks`` and ``total_subtasks``.  All rows are included,
    including failures, in costs and macro averages.
    """
    collected = list(rows)
    if not collected:
        raise ValueError("Phase 2 evaluation requires at least one row")
    by_system: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    task_sets: dict[str, set[str]] = defaultdict(set)
    required = {
        "task_id",
        "system",
        "f1",
        "em",
        "total_cost_usd",
        "cloud_input_tokens",
        "cloud_output_tokens",
    }
    for row in collected:
        missing = required.difference(row)
        if missing:
            raise ValueError(f"Phase 2 row is missing fields: {sorted(missing)}")
        system, task_id = str(row["system"]), str(row["task_id"])
        if system not in REQUIRED_SYSTEMS:
            raise ValueError(f"unsupported Phase 2 system: {system!r}")
        key = (system, task_id)
        if key in seen:
            raise ValueError(f"duplicate paired row: {key!r}")
        seen.add(key)
        by_system[system].append(row)
        task_sets[system].add(task_id)
    if set(by_system) != REQUIRED_SYSTEMS:
        raise ValueError("paired evaluation requires cloud-only, local-only, and static-colmo")
    if len({frozenset(value) for value in task_sets.values()}) != 1:
        raise ValueError("all systems must contain the same task IDs")

    summaries: dict[str, dict[str, Any]] = {}
    for system in SYSTEM_ORDER:
        items = by_system[system]
        successes = sum(float(item["em"]) == 1.0 for item in items)
        total_cost = sum(float(item["total_cost_usd"]) for item in items)
        citations = sum(int(item.get("citation_count", 0)) for item in items)
        valid_citations = sum(int(item.get("valid_citations", 0)) for item in items)
        claims = sum(int(item.get("claim_count", 0)) for item in items)
        supported_claims = sum(int(item.get("supported_claims", 0)) for item in items)
        total_subtasks = sum(int(item.get("total_subtasks", 0)) for item in items)
        delegated_subtasks = sum(int(item.get("delegated_subtasks", 0)) for item in items)
        incomplete_cost_events = sum(
            int(item.get("incomplete_cost_events", 0)) for item in items
        )
        cloud_tokens = sum(
            int(item["cloud_input_tokens"]) + int(item["cloud_output_tokens"]) for item in items
        )
        summaries[system] = {
            "n": len(items),
            "mean_f1": mean(float(item["f1"]) for item in items),
            "mean_em": mean(float(item["em"]) for item in items),
            "successful_tasks": successes,
            "total_cost_usd": total_cost,
            "cost_per_success_usd": cost_per_success(total_cost, successes),
            "cloud_tokens": cloud_tokens,
            "local_tokens": sum(
                int(item.get("local_input_tokens", 0)) + int(item.get("local_output_tokens", 0))
                for item in items
            ),
            "citation_validity": valid_citations / citations if citations else None,
            "evidence_validity": supported_claims / claims if claims else None,
            "delegation_share": delegated_subtasks / total_subtasks if total_subtasks else 0.0,
            "failures": sum(bool(item.get("error")) for item in items),
            "incomplete_cost_events": incomplete_cost_events,
            "cost_estimate_complete": incomplete_cost_events == 0,
            "mean_latency_ms": mean(float(item.get("latency_ms", 0.0)) for item in items),
        }
    cloud = summaries["cloud-only"]
    for system, summary in summaries.items():
        summary["quality_retention"] = quality_retention(summary["mean_f1"], cloud["mean_f1"])
        summary["cost_reduction"] = (
            cost_reduction(summary["total_cost_usd"], cloud["total_cost_usd"])
            if summary["cost_estimate_complete"] and cloud["cost_estimate_complete"]
            else None
        )
        summary["cloud_token_reduction"] = cloud_token_reduction(
            summary["cloud_tokens"], cloud["cloud_tokens"]
        )
    costs_complete = all(summary["cost_estimate_complete"] for summary in summaries.values())
    frontier = (
        set(
            pareto_frontier(
                [
                    {
                        "system": system,
                        "quality": summary["mean_f1"],
                        "cost": summary["total_cost_usd"],
                        "cloud_tokens": summary["cloud_tokens"],
                        "latency": summary["mean_latency_ms"],
                    }
                    for system, summary in summaries.items()
                ]
            )
        )
        if costs_complete
        else set()
    )
    for system, summary in summaries.items():
        summary["pareto_efficient"] = system in frontier if costs_complete else None
    return summaries


def render_phase2_report(
    summaries: Mapping[str, Mapping[str, Any]],
    *,
    source_label: str = "deterministic-cloud + real-local smoke data",
    title: str = "Phase 2 paired pilot report",
    scope_note: str = (
        "This is a connectivity and harness smoke result, not a model-quality claim or a final "
        "QASPER result."
    ),
    advance_note: str = (
        "Advance beyond smoke testing only after frozen, paired validation tasks and failure "
        "audits are recorded."
    ),
    uncertainty: Mapping[str, Any] | None = None,
    sensitivity: Mapping[str, Any] | None = None,
    failure_audit: Mapping[str, int] | None = None,
) -> str:
    """Render a stable Markdown report with an explicit non-generalization label."""
    if set(summaries) != REQUIRED_SYSTEMS:
        raise ValueError("report requires summaries for all three paired systems")
    lines = [
        f"# {title}",
        "",
        f"> Data source: **{source_label}**.",
        f"> {scope_note}",
        "",
        "## Results",
        "",
        "| System | N | Failures | F1 | EM | Quality retention | Cloud-token reduction | Total cost | Cost reduction | Delegation share | Citation validity | Evidence validity | Cost/success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEM_ORDER:
        item = summaries[system]

        def rate(name: str, values: Mapping[str, Any] = item) -> str:
            value = values[name]
            return "N/A" if value is None else f"{float(value):.1%}"

        cost_complete = bool(item.get("cost_estimate_complete", True))
        total_cost_text = (
            f"${float(item['total_cost_usd']):.6f}"
            if cost_complete
            else f"≥${float(item['total_cost_usd']):.6f}"
        )
        cps = item["cost_per_success_usd"]
        cps_text = (
            "N/A"
            if not cost_complete
            else ("∞" if cps == float("inf") else f"${float(cps):.6f}")
        )
        lines.append(
            f"| {system} | {item['n']} | {item['failures']} | {float(item['mean_f1']):.3f} | "
            f"{float(item['mean_em']):.3f} | {rate('quality_retention')} | "
            f"{rate('cloud_token_reduction')} | {total_cost_text} | "
            f"{rate('cost_reduction')} | {rate('delegation_share')} | "
            f"{rate('citation_validity')} | {rate('evidence_validity')} | {cps_text} |"
        )
    colmo = summaries["static-colmo"]
    token_change = float(colmo["cloud_token_reduction"])
    token_finding = (
        f"reduced cloud tokens by {token_change:.1%}"
        if token_change >= 0
        else f"increased cloud tokens by {-token_change:.1%}"
    )
    cost_change = colmo["cost_reduction"]
    if cost_change is None:
        cost_finding = "has no complete total-cost comparison"
    else:
        cost_change_value = float(cost_change)
        cost_finding = (
            f"reduced total configured cost by {cost_change_value:.1%}"
            if cost_change_value >= 0
            else f"increased total configured cost by {-cost_change_value:.1%}"
        )
    pareto_status = colmo.get("pareto_efficient")
    if pareto_status is None:
        pareto_finding = "has no defensible cost-based Pareto classification"
    elif bool(pareto_status):
        pareto_finding = "is on the measured quality/cost/cloud-token/latency Pareto frontier"
    else:
        pareto_finding = (
            "is dominated on measured quality, cost, cloud tokens, and latency by another system"
        )
    incomplete_cost_events = sum(
        int(summary.get("incomplete_cost_events", 0)) for summary in summaries.values()
    )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            f"- Static COLMo delegated {float(colmo['delegation_share']):.1%} of recorded subtasks.",
            f"- Against the cloud-only control, static COLMo {token_finding} and {cost_finding}; this is an observed paired result, not a general savings claim.",
            f"- Static COLMo {pareto_finding}.",
            "- Validity rates are deterministic source-link checks; they are not semantic entailment judgments.",
            (
                f"- Cost completeness: {incomplete_cost_events} model event(s) lack provider "
                "usage and therefore carry an incomplete cost estimate."
                if incomplete_cost_events
                else "- Cost completeness: all model-event cost estimates are complete."
            ),
            f"- {advance_note}",
        ]
    )
    if uncertainty is not None:
        estimates = uncertainty["estimates"]

        def interval(name: str, *, percent: bool = False, digits: int = 2) -> str:
            item = estimates[name]
            estimate = item["estimate"]
            low = item["ci95_low"]
            high = item["ci95_high"]
            if estimate is None or low is None or high is None:
                return "N/A"
            scale = 100.0 if percent else 1.0
            suffix = "%" if percent else ""
            return (
                f"{float(estimate) * scale:.{digits}f}{suffix} "
                f"[{float(low) * scale:.{digits}f}{suffix}, "
                f"{float(high) * scale:.{digits}f}{suffix}]"
            )

        lines.extend(
            [
                "",
                "## Paired uncertainty",
                "",
                (
                    f"Percentile 95% intervals from {int(uncertainty['samples']):,} seeded "
                    f"resamples of {int(uncertainty['clusters'])} document clusters. Deltas are "
                    "static COLMo minus cloud-only; failures remain in the sample."
                ),
                "",
                "| Estimand | Estimate [95% CI] | Favorable direction |",
                "|---|---:|---|",
                f"| F1 delta | {interval('f1_delta', digits=3)} | Higher |",
                f"| Quality retention | {interval('quality_retention', percent=True)} | Higher |",
                f"| Cost delta (USD/task) | {interval('cost_delta_usd', digits=6)} | Lower |",
                f"| Cloud-token delta (tokens/task) | {interval('cloud_token_delta', digits=1)} | Lower |",
                f"| Model-latency delta (ms/task) | {interval('latency_delta_ms', digits=1)} | Lower |",
            ]
        )
    if failure_audit:
        lines.extend(["", "## Failure audit", ""])
        for key, count in sorted(failure_audit.items()):
            lines.append(f"- `{key}`: {count}")
    if sensitivity is not None:
        if not bool(sensitivity.get("cost_estimate_complete", True)):
            lines.extend(
                [
                    "",
                    "## Local-compute price sensitivity",
                    "",
                    (
                        "Not computed because at least one compared model event has an "
                        "incomplete cost estimate."
                    ),
                ]
            )
            lines.append("")
            return "\n".join(lines)
        lines.extend(
            [
                "",
                "## Local-compute price sensitivity",
                "",
                "Measured local inference time is repriced; cloud token charges are held fixed.",
                "",
                "| Local GPU-hour rate | Cloud-only cost | Static COLMo cost | Cost reduction |",
                "|---:|---:|---:|---:|",
            ]
        )
        baseline = str(sensitivity["baseline"])
        candidate = str(sensitivity["candidate"])
        for scenario in sensitivity["scenarios"]:
            totals = scenario["system_total_cost_usd"]
            reduction = scenario["candidate_cost_reduction"]
            reduction_text = "N/A" if reduction is None else f"{float(reduction):.1%}"
            lines.append(
                f"| ${float(scenario['gpu_hour_rate_usd']):.2f} | "
                f"${float(totals[baseline]):.6f} | ${float(totals[candidate]):.6f} | "
                f"{reduction_text} |"
            )
        break_even = sensitivity["candidate_break_even_gpu_hour_usd"]
        if break_even is None:
            break_even_text = "undefined because no local runtime was recorded"
        elif float(break_even) < 0.0:
            break_even_text = (
                f"${float(break_even):.2f}/GPU-hour, so no nonnegative local-compute price "
                "breaks even under this cloud-token pattern"
            )
        else:
            break_even_text = f"${float(break_even):.2f}/GPU-hour"
        lines.extend(["", f"Static COLMo break-even rate: **{break_even_text}**."])
    lines.append("")
    return "\n".join(lines)
