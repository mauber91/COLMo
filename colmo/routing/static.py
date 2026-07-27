"""Small, inspectable routing policy for Phase 2 static delegation.

The policy is deliberately model-independent: a planner may suggest which
documents to inspect, but it cannot cause a worker to read a document outside
the normalized task input.
"""

from __future__ import annotations

from dataclasses import dataclass

from colmo.schemas import Task


@dataclass(frozen=True, slots=True)
class StaticRoute:
    """A normalized local-evidence job selected by the static policy."""

    subtask_id: str
    instruction: str
    document_ids: tuple[str, ...]


def static_route(
    task: Task,
    *,
    subtask_id: str,
    instruction: str,
    document_ids: list[str] | tuple[str, ...] | None = None,
) -> StaticRoute:
    """Normalize a planner suggestion into a safe, deterministic route.

    Unknown document IDs are discarded.  An empty or entirely invalid
    suggestion falls back to every task document, keeping the system useful
    when a planner has only document metadata available.
    """

    known_ids = tuple(document.document_id for document in task.documents)
    requested = tuple(document_ids or ())
    selected = tuple(document_id for document_id in requested if document_id in known_ids)
    if not selected:
        selected = known_ids
    return StaticRoute(
        subtask_id=subtask_id,
        instruction=instruction.strip() or task.question,
        document_ids=selected,
    )
