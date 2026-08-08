from __future__ import annotations

from pathlib import Path

import pytest

from colmo.phase2 import Phase2Checkpoint, _append_checkpoint, _load_checkpoints
from colmo.schemas import RunRecord


def _checkpoint() -> Phase2Checkpoint:
    record = RunRecord(
        run_id="run:a",
        experiment_id="experiment",
        system_name="static-colmo",
        task_id="a",
        dataset_version="v1",
        prompts_version="phase2-v1",
        router_version="static-v1",
    )
    return Phase2Checkpoint(
        experiment_id="experiment",
        config_sha256="a" * 64,
        fixture_sha256="b" * 64,
        system="static-colmo",
        task_id="a",
        row={"task_id": "a", "system": "static-colmo"},
        record=record,
        raw_result={"task_id": "a"},
    )


def test_checkpoint_round_trip_and_provenance_guard(tmp_path: Path) -> None:
    path = tmp_path / "checkpoints.jsonl"
    _append_checkpoint(path, _checkpoint())
    loaded = _load_checkpoints(
        path,
        experiment_id="experiment",
        config_sha256="a" * 64,
        fixture_sha256="b" * 64,
    )
    assert loaded[("static-colmo", "a")].record.run_id == "run:a"
    with pytest.raises(ValueError, match="provenance"):
        _load_checkpoints(
            path,
            experiment_id="experiment",
            config_sha256="c" * 64,
            fixture_sha256="b" * 64,
        )


def test_duplicate_checkpoint_cells_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "checkpoints.jsonl"
    item = _checkpoint()
    _append_checkpoint(path, item)
    _append_checkpoint(path, item)
    with pytest.raises(ValueError, match="duplicate checkpoint"):
        _load_checkpoints(
            path,
            experiment_id="experiment",
            config_sha256="a" * 64,
            fixture_sha256="b" * 64,
        )
