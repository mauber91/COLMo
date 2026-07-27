"""Versioned normalized task loading with split and leakage guardrails."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from colmo.schemas import Task, TaskSplit


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    preprocessing_version: str = Field(min_length=1)
    manifest_version: str = Field(min_length=1)
    splits: dict[TaskSplit, list[str]]
    frozen_test: bool = True

    @model_validator(mode="after")
    def split_ids_are_unique(self) -> DatasetManifest:
        seen: set[str] = set()
        for split in TaskSplit:
            ids = self.splits.setdefault(split, [])
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate task IDs within {split.value} split")
            overlap = seen.intersection(ids)
            if overlap:
                raise ValueError(f"task IDs cross splits: {sorted(overlap)}")
            seen.update(ids)
            self.splits[split] = sorted(ids)
        return self


class TaskLoader:
    """Load deterministic splits and strip grading labels for inference."""

    def __init__(self, tasks_path: str | Path, manifest_path: str | Path):
        self.tasks_path = Path(tasks_path)
        self.manifest_path = Path(manifest_path)
        self.manifest = DatasetManifest.model_validate_json(self.manifest_path.read_text())
        tasks = [
            Task.model_validate_json(line)
            for line in self.tasks_path.read_text().splitlines()
            if line.strip()
        ]
        self._tasks = {task.task_id: task for task in tasks}
        if len(self._tasks) != len(tasks):
            raise ValueError("task file contains duplicate task IDs")
        referenced = {task_id for ids in self.manifest.splits.values() for task_id in ids}
        unknown = referenced.difference(self._tasks)
        unassigned = set(self._tasks).difference(referenced)
        if unknown:
            raise ValueError(f"manifest references unknown tasks: {sorted(unknown)}")
        if unassigned:
            raise ValueError(f"tasks are missing from the split manifest: {sorted(unassigned)}")

    def load_split(
        self,
        split: TaskSplit | str,
        *,
        for_inference: bool = True,
        allow_frozen_test: bool = False,
    ) -> list[Task]:
        """Return a stable split; frozen test access requires an explicit opt-in."""
        split = TaskSplit(split)
        if split is TaskSplit.TEST and self.manifest.frozen_test and not allow_frozen_test:
            raise PermissionError("frozen test split requires allow_frozen_test=True")
        tasks = [self._tasks[task_id].model_copy(deep=True) for task_id in self.manifest.splits[split]]
        if for_inference:
            for task in tasks:
                task.reference_answer = None
                task.evidence = None
        return tasks
