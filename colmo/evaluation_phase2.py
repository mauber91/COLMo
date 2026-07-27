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
        }
    cloud = summaries["cloud-only"]
    for system, summary in summaries.items():
        summary["quality_retention"] = quality_retention(summary["mean_f1"], cloud["mean_f1"])
        summary["cost_reduction"] = cost_reduction(
            summary["total_cost_usd"], cloud["total_cost_usd"]
        )
        summary["cloud_token_reduction"] = cloud_token_reduction(
            summary["cloud_tokens"], cloud["cloud_tokens"]
        )
    return summaries


def render_phase2_report(
    summaries: Mapping[str, Mapping[str, Any]],
    *,
    source_label: str = "deterministic-cloud + real-local smoke data",
) -> str:
    """Render a stable Markdown report with an explicit non-generalization label."""
    if set(summaries) != REQUIRED_SYSTEMS:
        raise ValueError("report requires summaries for all three paired systems")
    lines = [
        "# Phase 2 paired pilot report",
        "",
        f"> Data source: **{source_label}**.",
        "> This is a connectivity and harness smoke result, not a model-quality claim or a final QASPER result.",
        "",
        "## Results",
        "",
        "| System | N | F1 | EM | Quality retention | Cloud-token reduction | Total cost | Cost reduction | Delegation share | Citation validity | Evidence validity | Cost/success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEM_ORDER:
        item = summaries[system]

        def rate(name: str, values: Mapping[str, Any] = item) -> str:
            value = values[name]
            return "N/A" if value is None else f"{float(value):.1%}"

        cps = item["cost_per_success_usd"]
        cps_text = "∞" if cps == float("inf") else f"${float(cps):.6f}"
        lines.append(
            f"| {system} | {item['n']} | {float(item['mean_f1']):.3f} | "
            f"{float(item['mean_em']):.3f} | {rate('quality_retention')} | "
            f"{rate('cloud_token_reduction')} | ${float(item['total_cost_usd']):.6f} | "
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
    cost_change = float(colmo["cost_reduction"])
    cost_finding = (
        f"reduced total configured cost by {cost_change:.1%}"
        if cost_change >= 0
        else f"increased total configured cost by {-cost_change:.1%}"
    )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            f"- Static COLMo delegated {float(colmo['delegation_share']):.1%} of recorded subtasks.",
            f"- Against this deterministic control, static COLMo {token_finding} and {cost_finding}; this is an observed smoke result, not a savings claim.",
            "- Validity rates are deterministic source-link checks; they are not semantic entailment judgments.",
            "- Advance beyond smoke testing only after frozen, paired validation tasks and failure audits are recorded.",
            "",
        ]
    )
    return "\n".join(lines)
