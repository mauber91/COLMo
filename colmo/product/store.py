"""Zero-dependency SQLite persistence and live repriced analytics for COLMo runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from colmo.schemas import Citation, TraceEvent
from colmo.systems.adaptive_colmo import RunEconomics, SubtaskOutcome


class DocumentMeta(BaseModel):
    document_id: str
    title: str
    tokens: int = 0


class HarnessRunResult(BaseModel):
    """Unified persisted result across adaptive, static, local_only, and cloud_only modes."""

    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    mode: str
    question: str
    cloud_model: str
    local_model: str
    documents_meta: list[DocumentMeta] = Field(default_factory=list)
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    subtask_outcomes: list[SubtaskOutcome] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    economics: RunEconomics = Field(default_factory=RunEconomics)
    status: str = "completed"
    error: str | None = None


class RunSummary(BaseModel):
    run_id: str
    created_at: str
    mode: str
    question: str
    cloud_model: str
    local_model: str
    status: str
    total_cost_usd: float
    estimated_cloud_only_cost_usd: float
    estimated_savings_pct: float
    cloud_tokens_offloaded_pct: float
    total_latency_ms: float
    escalations: int
    retries: int
    citations_count: int
    error: str | None = None


class RunStore:
    """Local-first SQLite store for orchestration runs, traces, and savings analytics."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    question TEXT NOT NULL,
                    cloud_model TEXT NOT NULL,
                    local_model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    estimated_cloud_only_cost_usd REAL NOT NULL,
                    estimated_savings_pct REAL NOT NULL,
                    cloud_tokens_offloaded_pct REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    escalations INTEGER NOT NULL,
                    retries INTEGER NOT NULL,
                    citations_count INTEGER NOT NULL,
                    error TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC)"
            )

    def save(self, result: HarnessRunResult) -> None:
        econ = result.economics
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, created_at, mode, question, cloud_model, local_model,
                    status, total_cost_usd, estimated_cloud_only_cost_usd,
                    estimated_savings_pct, cloud_tokens_offloaded_pct,
                    total_latency_ms, escalations, retries, citations_count,
                    error, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.created_at,
                    result.mode,
                    result.question,
                    result.cloud_model,
                    result.local_model,
                    result.status,
                    econ.total_cost_usd,
                    econ.estimated_cloud_only_cost_usd,
                    econ.estimated_savings_pct,
                    econ.cloud_tokens_offloaded_pct,
                    econ.total_latency_ms,
                    econ.escalations,
                    econ.retries,
                    len(result.citations),
                    result.error,
                    result.model_dump_json(),
                ),
            )

    def get(self, run_id: str) -> HarnessRunResult | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return HarnessRunResult.model_validate_json(str(row["payload_json"]))

    def list_runs(
        self,
        *,
        limit: int = 50,
        mode: str | None = None,
    ) -> list[RunSummary]:
        query = (
            "SELECT run_id, created_at, mode, question, cloud_model, local_model, "
            "status, total_cost_usd, estimated_cloud_only_cost_usd, "
            "estimated_savings_pct, cloud_tokens_offloaded_pct, total_latency_ms, "
            "escalations, retries, citations_count, error FROM runs"
        )
        params: list[Any] = []
        if mode:
            query += " WHERE mode = ?"
            params.append(mode)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            RunSummary(
                run_id=str(r["run_id"]),
                created_at=str(r["created_at"]),
                mode=str(r["mode"]),
                question=str(r["question"]),
                cloud_model=str(r["cloud_model"]),
                local_model=str(r["local_model"]),
                status=str(r["status"]),
                total_cost_usd=float(r["total_cost_usd"]),
                estimated_cloud_only_cost_usd=float(r["estimated_cloud_only_cost_usd"]),
                estimated_savings_pct=float(r["estimated_savings_pct"]),
                cloud_tokens_offloaded_pct=float(r["cloud_tokens_offloaded_pct"]),
                total_latency_ms=float(r["total_latency_ms"]),
                escalations=int(r["escalations"]),
                retries=int(r["retries"]),
                citations_count=int(r["citations_count"]),
                error=str(r["error"]) if r["error"] is not None else None,
            )
            for r in rows
        ]

    def delete(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        return cur.rowcount > 0

    def get_analytics(self, *, gpu_hour_cost_override: float | None = None) -> dict[str, Any]:
        """Compute aggregate economics across all stored runs, with optional GPU-hour repricing."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM runs ORDER BY created_at DESC LIMIT 500"
            ).fetchall()

        runs = [HarnessRunResult.model_validate_json(str(r["payload_json"])) for r in rows]
        if not runs:
            return {
                "total_runs": 0,
                "total_cost_usd": 0.0,
                "total_cloud_only_cost_usd": 0.0,
                "total_savings_usd": 0.0,
                "avg_savings_pct": 0.0,
                "avg_cloud_offload_pct": 0.0,
                "avg_latency_ms": 0.0,
                "total_escalations": 0,
                "total_retries": 0,
                "escalation_rate_pct": 0.0,
                "gpu_hour_cost_applied": gpu_hour_cost_override,
                "by_mode": {},
                "recent_series": [],
            }

        total_cost = 0.0
        total_counterfactual = 0.0
        total_offload = 0.0
        total_latency = 0.0
        total_escalations = 0
        total_retries = 0
        runs_with_escalation = 0

        by_mode_acc: dict[str, dict[str, float]] = {}
        series: list[dict[str, Any]] = []

        for run in runs:
            econ = run.economics
            local_cost = econ.local_cost_usd
            if gpu_hour_cost_override is not None:
                local_cost = (econ.local_latency_ms / 3_600_000.0) * gpu_hour_cost_override
            run_total = econ.cloud_cost_usd + local_cost
            cf = econ.estimated_cloud_only_cost_usd
            savings_usd = cf - run_total
            savings_pct = (savings_usd / cf) * 100.0 if cf > 0 else 0.0

            total_cost += run_total
            total_counterfactual += cf
            total_offload += econ.cloud_tokens_offloaded_pct
            total_latency += econ.total_latency_ms
            total_escalations += econ.escalations
            total_retries += econ.retries
            if econ.escalations > 0:
                runs_with_escalation += 1

            bucket = by_mode_acc.setdefault(
                run.mode,
                {
                    "count": 0.0,
                    "cost": 0.0,
                    "counterfactual": 0.0,
                    "latency_ms": 0.0,
                    "offload_pct": 0.0,
                    "escalations": 0.0,
                },
            )
            bucket["count"] += 1.0
            bucket["cost"] += run_total
            bucket["counterfactual"] += cf
            bucket["latency_ms"] += econ.total_latency_ms
            bucket["offload_pct"] += econ.cloud_tokens_offloaded_pct
            bucket["escalations"] += econ.escalations

            if len(series) < 20:
                series.append(
                    {
                        "run_id": run.run_id,
                        "mode": run.mode,
                        "question": run.question[:60],
                        "total_cost_usd": round(run_total, 6),
                        "cloud_only_cost_usd": round(cf, 6),
                        "savings_pct": round(savings_pct, 1),
                        "latency_ms": round(econ.total_latency_ms, 1),
                        "escalations": econ.escalations,
                    }
                )

        n = len(runs)
        total_savings = total_counterfactual - total_cost
        avg_savings_pct = (
            (total_savings / total_counterfactual) * 100.0
            if total_counterfactual > 0
            else 0.0
        )

        by_mode: dict[str, dict[str, Any]] = {}
        for mode_name, b in by_mode_acc.items():
            cnt = max(1.0, b["count"])
            mode_savings = (
                ((b["counterfactual"] - b["cost"]) / b["counterfactual"]) * 100.0
                if b["counterfactual"] > 0
                else 0.0
            )
            by_mode[mode_name] = {
                "runs": int(b["count"]),
                "avg_cost_usd": round(b["cost"] / cnt, 6),
                "avg_cloud_only_cost_usd": round(b["counterfactual"] / cnt, 6),
                "savings_pct": round(mode_savings, 1),
                "avg_latency_ms": round(b["latency_ms"] / cnt, 1),
                "avg_offload_pct": round(b["offload_pct"] / cnt, 1),
                "total_escalations": int(b["escalations"]),
            }

        return {
            "total_runs": n,
            "total_cost_usd": round(total_cost, 6),
            "total_cloud_only_cost_usd": round(total_counterfactual, 6),
            "total_savings_usd": round(total_savings, 6),
            "avg_savings_pct": round(avg_savings_pct, 1),
            "avg_cloud_offload_pct": round(total_offload / n, 1),
            "avg_latency_ms": round(total_latency / n, 1),
            "total_escalations": total_escalations,
            "total_retries": total_retries,
            "escalation_rate_pct": round((runs_with_escalation / n) * 100.0, 1),
            "gpu_hour_cost_applied": gpu_hour_cost_override,
            "by_mode": by_mode,
            "recent_series": list(reversed(series)),
        }


def serialize_sse(event_name: str, payload: Any) -> str:
    """Format a Server-Sent Event frame cleanly."""
    body = json.dumps(payload, ensure_ascii=False, default=str)
    return f"event: {event_name}\ndata: {body}\n\n"
