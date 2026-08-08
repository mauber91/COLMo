import json

import pytest

from colmo.phase1 import run_phase1_demo


def test_five_task_baseline_experiment_is_reproducible(tmp_path):
    output_dir = tmp_path / "experiment"
    report_path = tmp_path / "report.md"

    first = run_phase1_demo(output_dir=output_dir, report_path=report_path)
    first_records = (output_dir / "run_records.jsonl").read_bytes()
    first_calls = (output_dir / "traces" / "calls.jsonl").read_bytes()
    second = run_phase1_demo(output_dir=output_dir, report_path=report_path)

    assert first == second
    assert (output_dir / "run_records.jsonl").read_bytes() == first_records
    assert (output_dir / "traces" / "calls.jsonl").read_bytes() == first_calls
    assert len(first["per_task"]) == 10
    assert first["systems"]["cloud-only"]["mean_em"] == 1.0
    assert first["systems"]["local-only"]["mean_em"] == pytest.approx(0.6)
    assert first["systems"]["local-only"]["local_cost_usd"] > 0
    assert first["systems"]["local-only"]["cloud_input_tokens"] == 0
    assert first["systems"]["local-only"]["cloud_token_reduction"] == 1.0

    persisted = json.loads((output_dir / "results.json").read_text())
    assert persisted == first
    assert len((output_dir / "per_task.jsonl").read_text().splitlines()) == 10
    assert len((output_dir / "run_records.jsonl").read_text().splitlines()) == 10
    assert len((output_dir / "traces" / "calls.jsonl").read_text().splitlines()) == 10
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["manifest_version"] == "colmo-run-manifest-v1"
    assert set(manifest["inputs"]) >= {"config", "pricing", "dataset", "dependency_lock"}
    assert len(manifest["prompt_bundle_sha256"]) == 64
    assert "scripted mock models" in report_path.read_text()
