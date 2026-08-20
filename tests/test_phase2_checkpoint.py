from __future__ import annotations

from pathlib import Path

import pytest

from colmo.phase2 import (
    Phase2Checkpoint,
    _append_checkpoint,
    _load_checkpoints,
    _require_stable_served_identity,
    _served_models,
)
from colmo.schemas import ExecutionTier, OperationType, RunRecord, TraceEvent


def _checkpoint(*, input_provenance_sha256: str | None = "c" * 64) -> Phase2Checkpoint:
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
        input_provenance_sha256=input_provenance_sha256,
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
        input_provenance_sha256="c" * 64,
    )
    assert loaded[("static-colmo", "a")].record.run_id == "run:a"
    with pytest.raises(ValueError, match="provenance"):
        _load_checkpoints(
            path,
            experiment_id="experiment",
            config_sha256="c" * 64,
            fixture_sha256="b" * 64,
            input_provenance_sha256="c" * 64,
        )

    with pytest.raises(ValueError, match="provenance"):
        _load_checkpoints(
            path,
            experiment_id="experiment",
            config_sha256="a" * 64,
            fixture_sha256="b" * 64,
            input_provenance_sha256="d" * 64,
        )


def test_legacy_checkpoint_without_input_provenance_is_not_resumable(
    tmp_path: Path,
) -> None:
    path = tmp_path / "checkpoints.jsonl"
    _append_checkpoint(path, _checkpoint(input_provenance_sha256=None))

    with pytest.raises(ValueError, match="provenance"):
        _load_checkpoints(
            path,
            experiment_id="experiment",
            config_sha256="a" * 64,
            fixture_sha256="b" * 64,
            input_provenance_sha256="c" * 64,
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
            input_provenance_sha256="c" * 64,
        )


def test_served_identity_does_not_fall_back_to_the_requested_alias() -> None:
    record = _checkpoint().record
    record.events = [
        TraceEvent(
            event_id="missing",
            event_type=OperationType.PLANNING,
            tier=ExecutionTier.CLOUD,
            model="requested-alias",
            payload={"requested_model": "requested-alias", "served_model": None},
        ),
        TraceEvent(
            event_id="reported",
            event_type=OperationType.FINAL_SYNTHESIS,
            tier=ExecutionTier.CLOUD,
            model="provider-model",
            payload={"requested_model": "requested-alias", "served_model": "provider-model"},
        ),
    ]

    assert _served_models([record], ExecutionTier.CLOUD) == ["provider-model"]


def test_mixed_served_identities_cannot_be_aggregated() -> None:
    with pytest.raises(ValueError, match="mixed provider-reported cloud identities"):
        _require_stable_served_identity("cloud", ["served-v1", "served-v2"])
