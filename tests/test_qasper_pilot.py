from __future__ import annotations

import json
from pathlib import Path

from colmo.data.pilot import select_development_pilot
from colmo.schemas import Document, EvidenceSpan, Task


def _task(index: int, *, answer_kind: str, length: int) -> Task:
    document_id = f"doc-{index}"
    return Task(
        task_id=f"task-{index}",
        question=f"question {index}",
        documents=[Document(document_id=document_id, text="x" * length)],
        reference_answer=f"answer {index}",
        evidence=[EvidenceSpan(document_id=document_id, text="x")]
        if index % 2
        else None,
        metadata={
            "document_id": document_id,
            "answer_types": [answer_kind],
            "unanswerable": False,
        },
    )


def test_development_pilot_is_stable_stratified_and_document_diverse(tmp_path: Path) -> None:
    tasks = [
        _task(index, answer_kind="extractive" if index % 2 else "free_form", length=100 + index * 20)
        for index in range(12)
    ]
    source = tmp_path / "source.json"
    source.write_text("{}")
    split = tmp_path / "splits.json"
    split.write_text(
        json.dumps(
            {
                "format_version": "qasper-document-split-v1",
                "splits": {
                    "development": {
                        "task_ids": [task.task_id for task in tasks],
                        "document_ids": [task.documents[0].document_id for task in tasks],
                    },
                    "validation": {"task_ids": [], "document_ids": []},
                    "test": {"task_ids": [], "document_ids": []},
                },
            }
        )
    )

    first, first_manifest = select_development_pilot(
        tasks,
        split_manifest_path=split,
        source_path=source,
        size=8,
        seed=7,
    )
    second, second_manifest = select_development_pilot(
        tasks,
        split_manifest_path=split,
        source_path=source,
        size=8,
        seed=7,
    )

    assert [task.task_id for task in first] == [task.task_id for task in second]
    assert first_manifest == second_manifest
    assert len({item.document_id for item in first_manifest.tasks}) == 8
    assert {item.answer_kind for item in first_manifest.tasks} == {"extractive", "free_form"}
    assert {item.length_bucket for item in first_manifest.tasks} == {"short", "medium", "long"}
