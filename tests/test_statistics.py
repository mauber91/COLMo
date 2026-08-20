from __future__ import annotations

import pytest

from colmo.statistics import cost_sensitivity, paired_cluster_bootstrap


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task_id, document_id, baseline_f1, candidate_f1 in (
        ("a1", "doc-a", 1.0, 0.8),
        ("a2", "doc-a", 0.8, 0.7),
        ("b1", "doc-b", 0.6, 0.6),
    ):
        for system, f1, cloud_cost, local_latency, cloud_tokens in (
            ("cloud-only", baseline_f1, 0.01, 0.0, 100.0),
            ("static-colmo", candidate_f1, 0.012, 3_600.0, 120.0),
        ):
            rows.append(
                {
                    "task_id": task_id,
                    "document_id": document_id,
                    "system": system,
                    "f1": f1,
                    "total_cost_usd": cloud_cost + local_latency / 3_600_000 * 1.5,
                    "cloud_cost_usd": cloud_cost,
                    "cloud_input_tokens": cloud_tokens,
                    "cloud_output_tokens": 0.0,
                    "latency_ms": 10.0 + local_latency,
                    "local_latency_ms": local_latency,
                }
            )
    return rows


def test_cluster_bootstrap_is_seeded_and_uses_document_clusters() -> None:
    first = paired_cluster_bootstrap(_rows(), samples=500, seed=9)
    second = paired_cluster_bootstrap(_rows(), samples=500, seed=9)
    assert first == second
    assert first["tasks"] == 3
    assert first["clusters"] == 2
    estimates = first["estimates"]
    assert isinstance(estimates, dict)
    f1 = estimates["f1_delta"]
    assert f1["estimate"] == pytest.approx(-0.1)
    assert f1["ci95_low"] <= f1["estimate"] <= f1["ci95_high"]


def test_cost_sensitivity_reports_negative_break_even_when_cloud_cost_is_higher() -> None:
    result = cost_sensitivity(_rows())
    assert result["candidate_break_even_gpu_hour_usd"] < 0.0
    assert result["break_even_feasible_at_nonnegative_rate"] is False
    scenarios = result["scenarios"]
    assert scenarios[0]["candidate_cost_reduction"] < 0.0


def test_incomplete_cost_suppresses_cost_inference() -> None:
    rows = _rows()
    rows[0]["incomplete_cost_events"] = 1

    bootstrap = paired_cluster_bootstrap(rows, samples=20, seed=9)
    sensitivity = cost_sensitivity(rows)

    assert bootstrap["cost_estimate_complete"] is False
    assert bootstrap["estimates"]["cost_delta_usd"]["estimate"] is None
    assert sensitivity["cost_estimate_complete"] is False
    assert sensitivity["scenarios"] == []
    assert sensitivity["candidate_break_even_gpu_hour_usd"] is None
