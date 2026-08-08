from __future__ import annotations

import json

from colmo.config import load_app_config
from colmo.reproducibility import build_run_manifest, source_revision, write_run_manifest


def test_manifest_fingerprints_inputs_without_reading_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-appear")
    config_path = "configs/experiments/phase1-five-task.yaml"
    config = load_app_config(config_path)
    manifest = build_run_manifest(
        config=config,
        config_path=config_path,
        pricing_path="configs/pricing/phase1.yaml",
        dataset_path="tests/fixtures/phase1_tasks.jsonl",
        command="uv run colmo phase1-demo",
        selected_systems=["cloud-only", "local-only"],
        prompt_names=["cloud_only"],
    )

    serialized = manifest.model_dump_json()
    assert "must-not-appear" not in serialized
    assert manifest.inputs["dependency_lock"].path == "uv.lock"
    assert all(len(item.sha256) == 64 for item in manifest.inputs.values())
    assert len(manifest.source.source_state_sha256) == 64

    output = write_run_manifest(manifest, tmp_path / "manifest.json")
    assert json.loads(output.read_text())["experiment_id"] == "phase1-five-task"


def test_source_revision_is_stable_for_unchanged_source_tree():
    assert source_revision().source_state_sha256 == source_revision().source_state_sha256
