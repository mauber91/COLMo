from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from colmo.phase2 import Phase2Checkpoint
from colmo.reproducibility import RunManifest
from colmo.schemas import RunRecord

PHASE2_EXPERIMENTS = (
    "phase2-gx10-smoke",
    "phase2-lfm-smoke",
    "phase2-qasper-qwen-diagnostic-v1",
)


def _json_lines(path: Path) -> list[dict[str, Any]]:
    return [cast(dict[str, Any], json.loads(line)) for line in path.read_text().splitlines()]


def test_committed_phase2_artifacts_are_complete_and_internally_aligned() -> None:
    for experiment_name in PHASE2_EXPERIMENTS:
        root = Path("experiments") / experiment_name
        artifact = cast(dict[str, Any], json.loads((root / "results.json").read_text()))
        manifest = RunManifest.from_json((root / "manifest.json").read_text())
        per_task = _json_lines(root / "per_task.jsonl")
        records = [
            RunRecord.from_json(line)
            for line in (root / "run_records.jsonl").read_text().splitlines()
        ]
        checkpoints = [
            Phase2Checkpoint.from_json(line)
            for line in (root / "checkpoints.jsonl").read_text().splitlines()
        ]

        expected_rows = sum(int(summary["n"]) for summary in artifact["systems"].values())
        assert len(per_task) == len(records) == len(checkpoints) == expected_rows
        assert artifact["per_task"] == per_task
        assert manifest.experiment_id == artifact["experiment_id"]
        assert manifest.inputs["config"].sha256 == artifact["config_sha256"]
        assert manifest.inputs["dataset"].sha256 == artifact["fixture_sha256"]

        keys = [(str(row["system"]), str(row["task_id"])) for row in per_task]
        assert len(keys) == len(set(keys))
        assert keys == [(item.system, item.task_id) for item in checkpoints]
        assert keys == [(record.system_name, record.task_id) for record in records]
        assert per_task == [item.row for item in checkpoints]


def test_qasper_artifact_uses_exact_frozen_pilot_membership() -> None:
    root = Path("experiments/phase2-qasper-qwen-diagnostic-v1")
    artifact = cast(dict[str, Any], json.loads((root / "results.json").read_text()))
    selection = cast(
        dict[str, Any],
        json.loads(Path("configs/datasets/qasper-development-pilot-v1.json").read_text()),
    )
    selected_ids = [str(item["task_id"]) for item in selection["tasks"]]
    selected_documents = [str(item["document_id"]) for item in selection["tasks"]]
    assert selection["split"] == "development"
    assert len(selected_ids) == len(set(selected_ids)) == 20
    assert len(selected_documents) == len(set(selected_documents)) == 20
    for system in ("cloud-only", "local-only", "static-colmo"):
        observed = [
            str(row["task_id"])
            for row in artifact["per_task"]
            if row["system"] == system
        ]
        assert observed == selected_ids
