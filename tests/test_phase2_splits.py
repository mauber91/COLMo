from __future__ import annotations

import json

import pytest

from colmo.data.splits import build_qasper_split_manifest, read_split_manifest, write_split_manifest


def _task(document_id: str, question_id: str) -> dict:
    return {
        "task_id": f"{document_id}_{question_id}",
        "question": "What happened?",
        "documents": [{"document_id": document_id, "text": "paper text"}],
        "metadata": {"document_id": document_id, "dataset": "qasper"},
    }


def _tasks() -> list[dict]:
    return [_task(f"paper-{number}", q) for number in range(10) for q in ("a", "b")]


def test_manifest_is_deterministic_and_paper_disjoint() -> None:
    first = build_qasper_split_manifest(_tasks(), dataset_version="0.3", preprocessing_version="p2", seed=7)
    second = build_qasper_split_manifest(list(reversed(_tasks())), dataset_version="0.3", preprocessing_version="p2", seed=7)
    assert first == second
    documents = [document for split in first["splits"].values() for document in split["document_ids"]]
    assert len(documents) == len(set(documents)) == 10
    assert first["splits"]["development"]["task_count"] == 12
    assert first["splits"]["validation"]["task_count"] == 4
    assert first["splits"]["test"]["task_count"] == 4
    assert first["source_hash"] and len(first["task_hashes"]) == 20


def test_frozen_test_manifest_is_preserved(tmp_path) -> None:
    original = build_qasper_split_manifest(_tasks(), dataset_version="0.3", preprocessing_version="p2", seed=1)
    frozen_path = write_split_manifest(original, tmp_path / "phase2.json")
    current = build_qasper_split_manifest(
        _tasks(), dataset_version="0.3", preprocessing_version="p3", seed=999, frozen_test_manifest=frozen_path
    )
    assert current["frozen_test"] is True
    assert current["splits"]["test"]["document_ids"] == original["splits"]["test"]["document_ids"]
    assert current["splits"]["development"]["document_count"] + current["splits"]["validation"]["document_count"] == 8
    assert read_split_manifest(frozen_path)["manifest_hash"] == original["manifest_hash"]


def test_frozen_manifest_rejects_missing_test_papers() -> None:
    frozen = build_qasper_split_manifest(_tasks(), dataset_version="0.3", preprocessing_version="p2")
    reduced = [task for task in _tasks() if task["metadata"]["document_id"] != frozen["splits"]["test"]["document_ids"][0]]
    with pytest.raises(ValueError, match="absent"):
        build_qasper_split_manifest(reduced, dataset_version="0.3", preprocessing_version="p3", frozen_test_manifest=frozen)


def test_detects_task_document_mismatch() -> None:
    task = _task("paper-1", "a")
    task["documents"][0]["document_id"] = "paper-2"
    with pytest.raises(ValueError, match="inconsistent"):
        build_qasper_split_manifest([task], dataset_version="0.3", preprocessing_version="p2")


def test_manifest_is_json_serializable() -> None:
    manifest = build_qasper_split_manifest(_tasks(), dataset_version="0.3", preprocessing_version="p2")
    assert json.loads(json.dumps(manifest))["format_version"] == "qasper-document-split-v1"
