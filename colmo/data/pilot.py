"""Deterministic, document-diverse QASPER development-pilot selection."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

from pydantic import Field

from colmo.data.qasper import iter_qasper_tasks
from colmo.data.splits import read_split_manifest
from colmo.schemas import SchemaModel, Task, TaskSplit

PILOT_FORMAT_VERSION = "qasper-development-pilot-v1"


class PilotTaskSelection(SchemaModel):
    task_id: str
    document_id: str
    answer_kind: str
    length_bucket: str
    evidence_bucket: str


class PilotSelectionManifest(SchemaModel):
    format_version: str = PILOT_FORMAT_VERSION
    split: TaskSplit = TaskSplit.DEVELOPMENT
    seed: int
    requested_size: int = Field(gt=0)
    selected_size: int = Field(gt=0)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tasks: list[PilotTaskSelection]
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def load_qasper_source_tasks(path: str | Path) -> list[Task]:
    """Normalize the official QASPER JSON release into typed tasks."""
    raw = cast(dict[str, Any], json.loads(Path(path).read_text(encoding="utf-8")))
    tasks = list(iter_qasper_tasks(raw))
    if not tasks:
        raise ValueError("QASPER source produced no normalized tasks")
    return tasks


def _document_id(task: Task) -> str:
    value = task.metadata.get("document_id")
    if isinstance(value, str) and value:
        return value
    if len(task.documents) == 1:
        return task.documents[0].document_id
    raise ValueError(f"task {task.task_id!r} has no unique document ID")


def _answer_kind(task: Task) -> str:
    if bool(task.metadata.get("unanswerable")):
        return "unanswerable"
    values = task.metadata.get("answer_types")
    if isinstance(values, list):
        kinds = sorted({str(item) for item in values if item})
        if kinds:
            return "+".join(kinds)
    return "unknown"


def _evidence_bucket(task: Task) -> str:
    count = len(task.evidence or [])
    if count == 0:
        return "none"
    if count == 1:
        return "one"
    return "multiple"


def _length_thresholds(tasks: Iterable[Task]) -> tuple[int, int]:
    by_document = {
        _document_id(task): sum(len(document.text) for document in task.documents)
        for task in tasks
    }
    lengths = sorted(by_document.values())
    if not lengths:
        raise ValueError("cannot stratify an empty task collection")
    return lengths[(len(lengths) - 1) // 3], lengths[(2 * (len(lengths) - 1)) // 3]


def _length_bucket(task: Task, thresholds: tuple[int, int]) -> str:
    length = sum(len(document.text) for document in task.documents)
    if length <= thresholds[0]:
        return "short"
    if length <= thresholds[1]:
        return "medium"
    return "long"


def select_development_pilot(
    tasks: Iterable[Task],
    *,
    split_manifest_path: str | Path,
    source_path: str | Path,
    size: int = 20,
    seed: int = 42,
) -> tuple[list[Task], PilotSelectionManifest]:
    """Select a stable, document-diverse pilot across three diagnostic axes.

    The round-robin selection maximizes stratum coverage while admitting at
    most one question per paper. The full development split remains available
    for later runs; no validation or frozen-test ID can enter this pilot.
    """
    if size <= 0:
        raise ValueError("pilot size must be greater than zero")
    split_manifest_path = Path(split_manifest_path)
    source_path = Path(source_path)
    split_manifest = read_split_manifest(split_manifest_path)
    development_ids = set(
        split_manifest["splits"][TaskSplit.DEVELOPMENT.value]["task_ids"]
    )
    development = sorted(
        (task for task in tasks if task.task_id in development_ids),
        key=lambda task: task.task_id,
    )
    missing = development_ids.difference(task.task_id for task in development)
    if missing:
        raise ValueError(f"QASPER source is missing development tasks: {sorted(missing)[:5]}")
    available_documents = {_document_id(task) for task in development}
    if size > len(available_documents):
        raise ValueError(
            f"pilot size {size} exceeds {len(available_documents)} unique development documents"
        )

    thresholds = _length_thresholds(development)
    grouped: dict[tuple[str, str, str], list[Task]] = defaultdict(list)
    for task in development:
        key = (
            _answer_kind(task),
            _length_bucket(task, thresholds),
            _evidence_bucket(task),
        )
        grouped[key].append(task)
    rng = random.Random(seed)
    for candidates in grouped.values():
        rng.shuffle(candidates)

    selected: list[Task] = []
    selected_documents: set[str] = set()
    strata = sorted(grouped)
    while len(selected) < size:
        made_progress = False
        for stratum in strata:
            candidates = grouped[stratum]
            while candidates and _document_id(candidates[-1]) in selected_documents:
                candidates.pop()
            if not candidates:
                continue
            task = candidates.pop()
            selected.append(task)
            selected_documents.add(_document_id(task))
            made_progress = True
            if len(selected) == size:
                break
        if not made_progress:
            raise AssertionError("document-diverse pilot selection exhausted candidates")

    selected.sort(key=lambda task: task.task_id)
    selections = [
        PilotTaskSelection(
            task_id=task.task_id,
            document_id=_document_id(task),
            answer_kind=_answer_kind(task),
            length_bucket=_length_bucket(task, thresholds),
            evidence_bucket=_evidence_bucket(task),
        )
        for task in selected
    ]
    manifest_payload = {
        "format_version": PILOT_FORMAT_VERSION,
        "split": TaskSplit.DEVELOPMENT.value,
        "seed": seed,
        "requested_size": size,
        "selected_size": len(selections),
        "source_sha256": _sha256_bytes(source_path.read_bytes()),
        "split_manifest_sha256": _sha256_bytes(split_manifest_path.read_bytes()),
        "tasks": [item.model_dump(mode="json") for item in selections],
    }
    manifest = PilotSelectionManifest(
        format_version=PILOT_FORMAT_VERSION,
        split=TaskSplit.DEVELOPMENT,
        seed=seed,
        requested_size=size,
        selected_size=len(selections),
        source_sha256=str(manifest_payload["source_sha256"]),
        split_manifest_sha256=str(manifest_payload["split_manifest_sha256"]),
        tasks=selections,
        manifest_sha256=_sha256_bytes(_canonical_json(manifest_payload)),
    )
    return selected, manifest


def write_pilot_artifacts(
    tasks: list[Task],
    manifest: PilotSelectionManifest,
    *,
    tasks_path: str | Path,
    manifest_path: str | Path,
) -> tuple[Path, Path]:
    task_output = Path(tasks_path)
    manifest_output = Path(manifest_path)
    task_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    task_output.write_text("".join(task.to_json() + "\n" for task in tasks), encoding="utf-8")
    manifest_output.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return task_output, manifest_output
