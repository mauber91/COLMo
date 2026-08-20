from __future__ import annotations

import json
from pathlib import Path

import pytest

from colmo.config import load_app_config
from colmo.reproducibility import (
    RunInputProvenance,
    SourceRevision,
    build_run_input_provenance,
    build_run_manifest,
    source_revision,
    write_run_manifest,
)


def test_manifest_fingerprints_inputs_without_reading_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-appear")
    config_path = "configs/experiments/phase1-five-task.yaml"
    config = load_app_config(config_path)
    input_provenance = build_run_input_provenance(
        pricing_path="configs/pricing/phase1.yaml",
        prompt_version=config.experiment.prompt_version,
        prompt_names=["cloud_only"],
    )
    manifest = build_run_manifest(
        config=config,
        config_path=config_path,
        pricing_path="configs/pricing/phase1.yaml",
        dataset_path="tests/fixtures/phase1_tasks.jsonl",
        command="uv run colmo phase1-demo",
        selected_systems=["cloud-only", "local-only"],
        prompt_names=["cloud_only"],
        served_model_identities={"cloud": []},
        input_provenance=input_provenance,
    )

    serialized = manifest.model_dump_json()
    assert "must-not-appear" not in serialized
    assert manifest.inputs["dependency_lock"].path == "uv.lock"
    assert all(len(item.sha256) == 64 for item in manifest.inputs.values())
    assert len(manifest.source.source_state_sha256) == 64
    assert manifest.served_model_identities["cloud"] == []

    output = write_run_manifest(manifest, tmp_path / "manifest.json")
    assert json.loads(output.read_text())["experiment_id"] == "phase1-five-task"


def test_source_revision_is_stable_for_unchanged_source_tree():
    assert source_revision().source_state_sha256 == source_revision().source_state_sha256


def test_run_input_provenance_digest_covers_pricing_prompts_and_source() -> None:
    provenance = RunInputProvenance(
        pricing_sha256="a" * 64,
        prompt_bundle_sha256="b" * 64,
        source=SourceRevision(
            git_commit="commit",
            dirty=False,
            source_state_sha256="c" * 64,
        ),
    )

    assert (
        provenance.digest_sha256()
        == RunInputProvenance.model_validate(provenance.model_dump()).digest_sha256()
    )
    assert (
        provenance.digest_sha256()
        != provenance.model_copy(update={"pricing_sha256": "d" * 64}).digest_sha256()
    )
    assert (
        provenance.digest_sha256()
        != provenance.model_copy(update={"prompt_bundle_sha256": "e" * 64}).digest_sha256()
    )
    assert (
        provenance.digest_sha256()
        != provenance.model_copy(update={"dependency_lock_sha256": "2" * 64}).digest_sha256()
    )
    assert (
        provenance.digest_sha256()
        != provenance.model_copy(update={"split_manifest_sha256": "1" * 64}).digest_sha256()
    )
    assert (
        provenance.digest_sha256()
        != provenance.model_copy(
            update={
                "source": provenance.source.model_copy(update={"source_state_sha256": "f" * 64})
            }
        ).digest_sha256()
    )


def test_manifest_rejects_pricing_changed_after_provenance_capture(
    tmp_path: Path,
) -> None:
    config_path = "configs/experiments/phase1-five-task.yaml"
    config = load_app_config(config_path)
    pricing_path = tmp_path / "pricing.yaml"
    pricing_path.write_bytes(Path("configs/pricing/phase1.yaml").read_bytes())
    input_provenance = build_run_input_provenance(
        pricing_path=pricing_path,
        prompt_version=config.experiment.prompt_version,
        prompt_names=["cloud_only"],
    )
    pricing_path.write_text(pricing_path.read_text() + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="pricing input changed"):
        build_run_manifest(
            config=config,
            config_path=config_path,
            pricing_path=pricing_path,
            dataset_path="tests/fixtures/phase1_tasks.jsonl",
            command="uv run colmo phase1-demo",
            selected_systems=["cloud-only"],
            prompt_names=["cloud_only"],
            input_provenance=input_provenance,
        )


def test_source_revision_always_hashes_installed_package_contents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    module = package / "module.py"
    module.write_text("VALUE = 1\n", encoding="utf-8")
    def consumer_git(_root: Path, *args: str) -> str:
        return "consumer-commit\n" if args[:2] == ("rev-parse", "HEAD") else ""

    monkeypatch.setattr("colmo.reproducibility._git_output", consumer_git)

    first = source_revision(tmp_path, package_root=package)
    module.write_text("VALUE = 2\n", encoding="utf-8")
    second = source_revision(tmp_path, package_root=package)

    assert first.git_commit == "consumer-commit"
    assert first.source_state_sha256 != second.source_state_sha256


def test_manifest_rejects_split_changed_after_provenance_capture(tmp_path: Path) -> None:
    config_path = "configs/experiments/phase1-five-task.yaml"
    config = load_app_config(config_path)
    split_path = tmp_path / "split.json"
    split_path.write_text('{"tasks":["a"]}\n', encoding="utf-8")
    config.data.split_manifest = str(split_path)
    input_provenance = build_run_input_provenance(
        pricing_path="configs/pricing/phase1.yaml",
        prompt_version=config.experiment.prompt_version,
        prompt_names=["cloud_only"],
        split_manifest_path=split_path,
    )
    split_path.write_text('{"tasks":["b"]}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="split-manifest input changed"):
        build_run_manifest(
            config=config,
            config_path=config_path,
            pricing_path="configs/pricing/phase1.yaml",
            dataset_path="tests/fixtures/phase1_tasks.jsonl",
            command="uv run colmo phase1-demo",
            selected_systems=["cloud-only"],
            prompt_names=["cloud_only"],
            input_provenance=input_provenance,
        )
