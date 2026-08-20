import pytest

from colmo.evaluation_phase2 import citation_is_valid, evaluate_phase2, render_phase2_report


def _rows():
    rows = []
    for system, f1, cost, cloud, delegated in (
        ("cloud-only", 1.0, 1.0, 100, 0),
        ("local-only", 0.7, 0.2, 0, 0),
        ("static-colmo", 0.9, 0.4, 30, 3),
    ):
        for task_id in ("a", "b"):
            rows.append({
                "task_id": task_id, "system": system, "f1": f1, "em": 1.0,
                "total_cost_usd": cost, "cloud_input_tokens": cloud,
                "cloud_output_tokens": 0, "local_input_tokens": 4,
                "valid_citations": 1, "citation_count": 1,
                "supported_claims": 2, "claim_count": 2,
                "delegated_subtasks": delegated, "total_subtasks": 3,
                "incomplete_cost_events": int(system == "cloud-only" and task_id == "a"),
            })
    return rows


def test_paired_phase2_summary_and_report_are_stable():
    summaries = evaluate_phase2(_rows())
    colmo = summaries["static-colmo"]
    assert colmo["quality_retention"] == pytest.approx(0.9)
    assert colmo["cloud_token_reduction"] == pytest.approx(0.7)
    assert colmo["delegation_share"] == pytest.approx(1.0)
    assert colmo["citation_validity"] == pytest.approx(1.0)
    assert summaries["cloud-only"]["incomplete_cost_events"] == 1
    report = render_phase2_report(summaries)
    assert "deterministic-cloud + real-local smoke data" in report
    assert "static-colmo" in report
    assert "1 model event(s) lack provider usage" in report


def test_rows_must_be_complete_and_paired():
    rows = _rows()
    rows.pop()
    with pytest.raises(ValueError, match="same task IDs"):
        evaluate_phase2(rows)


def test_citation_validity_checks_source_and_chunk_and_text():
    evidence = [{"document_id": "d1", "chunk_id": "c1", "text": "The result is 42."}]
    assert citation_is_valid({"document_id": "d1", "chunk_id": "c1", "evidence_text": "42"}, evidence)
    assert not citation_is_valid({"document_id": "d1", "chunk_id": "other"}, evidence)
    assert not citation_is_valid({"document_id": "d2", "chunk_id": "c1"}, evidence)
