"""Deterministic, document-level split manifests for reproducible experiments.

The manifest is deliberately JSON-native so it can be checked into an
experiment directory and used independently of the runner's task schema.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

from colmo.schemas import Task, TaskSplit

MANIFEST_FORMAT_VERSION = "qasper-document-split-v1"


def normalize_split_input_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Accept both normalized Tasks and the repository's legacy QASPER JSONL."""
    value = dict(row)
    if "task_id" in value:
        return value
    task_id = value.get("id")
    document_id = value.get("document_id") or (
        task_id.split("_", 1)[0] if isinstance(task_id, str) else None
    )
    if not task_id or not document_id or not value.get("document"):
        raise ValueError("input row is neither a normalized Task nor a legacy QASPER row")
    return {
        "task_id": task_id,
        "question": value["question"],
        "documents": [{"document_id": document_id, "text": value["document"]}],
        "reference_answer": value.get("gold_answers") or value.get("answer") or None,
        "metadata": {
            "document_id": document_id,
            "answer_types": value.get("gold_answer_types", []),
            "unanswerable": value.get("unanswerable", False),
        },
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _task_mapping(task: Task | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(task, Task):
        return task.model_dump(mode="json", exclude_none=True)
    return dict(task)


def document_id_for_task(task: Task | Mapping[str, Any]) -> str:
    """Return the one paper/document ID assigned to a QASPER task.

    QASPER normalization stores it in metadata; accepting a single document
    also makes this utility usable on minimally normalized task artifacts.
    """
    value = _task_mapping(task)
    document_id = value.get("metadata", {}).get("document_id")
    documents = value.get("documents", [])
    document_ids = {document.get("document_id") for document in documents if document.get("document_id")}
    if document_id is None and len(document_ids) == 1:
        document_id = next(iter(document_ids))
    if not isinstance(document_id, str) or not document_id:
        raise ValueError(f"Task {value.get('task_id', '<unknown>')!r} has no document_id")
    if document_ids and document_ids != {document_id}:
        raise ValueError(f"Task {value.get('task_id', '<unknown>')!r} has inconsistent document IDs")
    return document_id


def read_split_manifest(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a split manifest written by this module."""
    manifest = cast(dict[str, Any], json.loads(Path(path).read_text()))
    if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise ValueError("Not a supported QASPER document split manifest")
    return manifest


def _frozen_test_document_ids(frozen_test_manifest: Mapping[str, Any] | str | Path | None) -> set[str]:
    if frozen_test_manifest is None:
        return set()
    if isinstance(frozen_test_manifest, (str, Path)):
        frozen_test_manifest = read_split_manifest(frozen_test_manifest)
    splits = frozen_test_manifest.get("splits", {})
    document_ids = splits.get(TaskSplit.TEST.value, {}).get("document_ids", [])
    if not isinstance(document_ids, list) or any(not isinstance(item, str) for item in document_ids):
        raise ValueError("Frozen manifest must contain splits.test.document_ids")
    return set(document_ids)


def build_qasper_split_manifest(
    tasks: Iterable[Task | Mapping[str, Any]],
    *,
    dataset_version: str,
    preprocessing_version: str,
    seed: int = 42,
    development_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    frozen_test_manifest: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic, paper-disjoint development/validation/test manifest.

    If ``frozen_test_manifest`` is supplied, all and only its known test papers
    remain in test; the remaining papers are allocated to development and
    validation. This prevents accidental test-set drift between phases.
    """
    if not dataset_version or not preprocessing_version:
        raise ValueError("dataset_version and preprocessing_version are required")
    if not 0 < development_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if development_fraction + validation_fraction >= 1:
        raise ValueError("development_fraction + validation_fraction must be below one")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_task_ids: set[str] = set()
    for raw_task in tasks:
        task = _task_mapping(raw_task)
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Every task must have a non-empty task_id")
        if task_id in seen_task_ids:
            raise ValueError(f"Duplicate task_id: {task_id}")
        seen_task_ids.add(task_id)
        grouped[document_id_for_task(task)].append(task)
    if not grouped:
        raise ValueError("Cannot split an empty task collection")

    frozen_test_ids = _frozen_test_document_ids(frozen_test_manifest)
    unknown_frozen_ids = frozen_test_ids - set(grouped)
    if unknown_frozen_ids:
        raise ValueError(f"Frozen test documents absent from supplied tasks: {sorted(unknown_frozen_ids)}")

    document_ids = sorted(grouped)
    unfrozen = [document_id for document_id in document_ids if document_id not in frozen_test_ids]
    random.Random(seed).shuffle(unfrozen)
    if frozen_test_ids:
        test_ids = sorted(frozen_test_ids)
        # Preserve the requested development:validation ratio for the remaining papers.
        development_count = round(len(unfrozen) * development_fraction / (development_fraction + validation_fraction))
        development_ids = sorted(unfrozen[:development_count])
        validation_ids = sorted(unfrozen[development_count:])
    else:
        development_count = round(len(document_ids) * development_fraction)
        validation_count = round(len(document_ids) * validation_fraction)
        development_ids = sorted(unfrozen[:development_count])
        validation_ids = sorted(unfrozen[development_count : development_count + validation_count])
        test_ids = sorted(unfrozen[development_count + validation_count :])

    allocation = {
        TaskSplit.DEVELOPMENT.value: development_ids,
        TaskSplit.VALIDATION.value: validation_ids,
        TaskSplit.TEST.value: test_ids,
    }
    flattened = [item for ids in allocation.values() for item in ids]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(document_ids):
        raise AssertionError("Document leakage or incomplete split allocation")

    split_entries: dict[str, dict[str, Any]] = {}
    for split, ids in allocation.items():
        task_ids = sorted(task["task_id"] for document_id in ids for task in grouped[document_id])
        split_entries[split] = {
            "document_ids": ids,
            "task_ids": task_ids,
            "document_count": len(ids),
            "task_count": len(task_ids),
        }
    task_hashes = {task["task_id"]: _sha256(task) for tasks_for_doc in grouped.values() for task in tasks_for_doc}
    source_hash = _sha256({document_id: sorted(task["task_id"] for task in items) for document_id, items in sorted(grouped.items())})
    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "dataset": "qasper",
        "dataset_version": dataset_version,
        "preprocessing_version": preprocessing_version,
        "seed": seed,
        "fractions": {"development": development_fraction, "validation": validation_fraction},
        "source_hash": source_hash,
        "task_hashes": dict(sorted(task_hashes.items())),
        "frozen_test": frozen_test_manifest is not None,
        "splits": split_entries,
    }
    manifest["manifest_hash"] = _sha256(manifest)
    return manifest


def write_split_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Persist a canonical manifest; parent directories are created if needed."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return output
