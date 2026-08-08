from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CallRecord:
    timestamp: float
    system: str
    stage: str
    role: str  # cloud | local
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    cached_input_tokens: int = 0
    boundary_bytes: int = 0
    source_bytes: int = 0
    payload_sha256: str = ""
    canaries_sent: list[str] = field(default_factory=list)
    example_id: str = ""
    subtask_id: str = ""


@dataclass
class RunSummary:
    system: str
    example_id: str
    success: bool
    answer: str = ""
    gold: str = ""
    total_cloud_tokens: int = 0
    total_cloud_input_tokens: int = 0
    total_cloud_output_tokens: int = 0
    total_cloud_cached_input_tokens: int = 0
    total_local_tokens: int = 0
    total_local_input_tokens: int = 0
    total_local_output_tokens: int = 0
    cloud_cost_usd: float = 0.0
    local_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    total_boundary_bytes: int = 0
    total_source_bytes: int = 0
    exposure_by_stage: dict[str, dict[str, int]] = field(default_factory=dict)
    canaries_exposed: list[str] = field(default_factory=list)
    canaries_leaked: list[str] = field(default_factory=list)
    retries: int = 0
    escalations: int = 0
    error: str = ""


class AccountingLogger:
    """Append-only JSONL logger for per-call and per-example accounting."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.log_dir / "calls.jsonl"
        self.runs_path = self.log_dir / "runs.jsonl"
        self.clock = clock

    def log_call(self, record: CallRecord) -> None:
        with self.calls_path.open("a") as f:
            f.write(json.dumps(asdict(record)) + "\n")

    def log_run(self, summary: RunSummary) -> None:
        with self.runs_path.open("a") as f:
            f.write(json.dumps(asdict(summary)) + "\n")

    def record_llm_call(
        self,
        *,
        system: str,
        stage: str,
        role: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cost_usd: float,
        cached_input_tokens: int = 0,
        boundary_bytes: int = 0,
        source_bytes: int = 0,
        payload_sha256: str = "",
        canaries_sent: list[str] | None = None,
        example_id: str = "",
        subtask_id: str = "",
    ) -> CallRecord:
        record = CallRecord(
            timestamp=self.clock(),
            system=system,
            stage=stage,
            role=role,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            cached_input_tokens=cached_input_tokens,
            boundary_bytes=boundary_bytes,
            source_bytes=source_bytes,
            payload_sha256=payload_sha256,
            canaries_sent=canaries_sent or [],
            example_id=example_id,
            subtask_id=subtask_id,
        )
        self.log_call(record)
        return record
