"""COLMoHarness: the public Python SDK for cloud-orchestrated local models."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from colmo.harness.adapters.base import GenerationConfig, ModelClient
from colmo.product.config import HarnessConfig, demo_harness_config, load_harness_config
from colmo.product.ingestion import documents_from_texts, load_documents_from_paths
from colmo.product.providers import build_clients_from_config
from colmo.product.store import DocumentMeta, HarnessRunResult, RunStore
from colmo.schemas import Document, ExecutionTier, Task
from colmo.systems.adaptive_colmo import (
    AdaptiveCOLMoSystem,
    AdaptivePolicy,
    EventCallback,
    OrchestrationEvent,
    SubtaskOutcome,
    compute_run_economics,
    count_text_tokens,
)
from colmo.systems.static_colmo import StaticCOLMoSystem
from colmo.systems.typed_baselines import cloud_only_typed, local_only_typed

ExecutionMode = Literal["adaptive", "static", "local_only", "cloud_only"]


class COLMoHarness:
    """High-level harness to orchestrate local small models with a SOTA cloud supervisor.

    Example::

        harness = COLMoHarness.demo()
        result = harness.run_sync(
            "What caused the latency spike?",
            files=["postmortem.md"],
        )
        print(result.answer)
        print(f"Saved {result.economics.estimated_savings_pct:.1f}% vs cloud-only")
    """

    def __init__(
        self,
        *,
        config: HarnessConfig | None = None,
        cloud: ModelClient | None = None,
        local: ModelClient | None = None,
        store: RunStore | None = None,
    ) -> None:
        self.config = config or load_harness_config()
        default_cloud, default_local = build_clients_from_config(self.config)
        self.cloud: ModelClient = cloud or default_cloud
        self.local: ModelClient = local or default_local
        self.store: RunStore = store or RunStore(self.config.db_path)

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> COLMoHarness:
        """Create a harness from a YAML config file (or ~/.colmo/config.yaml)."""
        return cls(config=load_harness_config(path))

    @classmethod
    def demo(cls, *, db_path: str | Path | None = None) -> COLMoHarness:
        """Create an offline, zero-setup demo harness ready to run immediately."""
        return cls(config=demo_harness_config(db_path=db_path))

    async def run(
        self,
        question: str,
        *,
        documents: Sequence[Document] | None = None,
        files: Sequence[str | Path] | None = None,
        texts: Sequence[str] | None = None,
        mode: ExecutionMode | None = None,
        policy: AdaptivePolicy | None = None,
        on_event: EventCallback | None = None,
        persist: bool = True,
    ) -> HarnessRunResult:
        """Execute a task using the selected orchestration mode and persist its trace."""
        resolved_docs = self._resolve_documents(documents=documents, files=files, texts=texts)
        selected_mode: ExecutionMode = mode or self.config.default_mode
        active_policy = policy or self.config.policy
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        task = Task(task_id=run_id, question=question.strip(), documents=resolved_docs)
        docs_meta = [
            DocumentMeta(
                document_id=d.document_id,
                title=d.title or d.document_id,
                tokens=int(d.metadata.get("tokens") or count_text_tokens(d.text)),
            )
            for d in resolved_docs
        ]
        gen_cfg = GenerationConfig(temperature=self.config.temperature)
        started = time.perf_counter()

        async def emit_simple(
            stage: str,
            status: Literal["started", "completed", "warning", "failed"],
            message: str,
            tier: ExecutionTier = ExecutionTier.SYSTEM,
        ) -> None:
            if on_event is None:
                return
            ev = OrchestrationEvent(
                stage=stage,
                status=status,
                message=message,
                tier=tier,
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 1),
            )
            maybe = on_event(ev)
            if inspect.isawaitable(maybe):
                await maybe

        if selected_mode == "adaptive":
            system = AdaptiveCOLMoSystem(
                self.cloud,
                self.local,
                policy=active_policy,
                generation_config=gen_cfg,
                chunking_config=self.config.chunking,
            )
            res = await system.run(task, on_event=on_event)
            result = HarnessRunResult(
                run_id=run_id,
                mode="adaptive",
                question=task.question,
                cloud_model=self.cloud.model,
                local_model=self.local.model,
                documents_meta=docs_meta,
                answer=res.answer,
                citations=res.citations,
                subtask_outcomes=res.subtask_outcomes,
                trace=res.trace,
                economics=res.economics,
                status="failed" if res.error else "completed",
                error=res.error,
            )
        elif selected_mode == "static":
            await emit_simple(
                "static",
                "started",
                f"Running static plan → local extract → cloud synthesis ({self.local.model} + {self.cloud.model})...",
                ExecutionTier.LOCAL,
            )
            static_sys = StaticCOLMoSystem(
                self.cloud,
                self.local,
                generation_config=gen_cfg,
                chunking_config=self.config.chunking,
                planner_max_subtasks=active_policy.planner_max_subtasks,
            )
            sres = await static_sys.run(task)
            elapsed = (time.perf_counter() - started) * 1000.0
            outcomes = [
                SubtaskOutcome(
                    subtask_id=lr.subtask_id,
                    instruction=next(
                        (r.instruction for r in sres.routes if r.subtask_id == lr.subtask_id),
                        task.question,
                    ),
                    document_ids=next(
                        (r.document_ids for r in sres.routes if r.subtask_id == lr.subtask_id),
                        [],
                    ),
                    status="failed" if lr.error or not lr.valid_citations else "verified_local",
                    finding=lr.finding,
                    valid_citations=lr.valid_citations,
                    invalid_citations=lr.invalid_citations,
                    attempts=1,
                    error=lr.error,
                )
                for lr in sres.local_results
            ]
            econ = compute_run_economics(
                task=task,
                trace=sres.trace,
                cloud_client=self.cloud,
                total_elapsed_ms=elapsed,
            )
            await emit_simple(
                "static",
                "failed" if sres.error else "completed",
                sres.error or f"Static COLMo completed ({len(sres.citations)} citations).",
                ExecutionTier.CLOUD,
            )
            result = HarnessRunResult(
                run_id=run_id,
                mode="static",
                question=task.question,
                cloud_model=self.cloud.model,
                local_model=self.local.model,
                documents_meta=docs_meta,
                answer=sres.answer,
                citations=sres.citations,
                subtask_outcomes=outcomes,
                trace=sres.trace,
                economics=econ,
                status="failed" if sres.error else "completed",
                error=sres.error,
            )
        elif selected_mode == "local_only":
            await emit_simple(
                "local_only",
                "started",
                f"Running local small model ({self.local.model}) directly over all documents...",
                ExecutionTier.LOCAL,
            )
            local_sys = local_only_typed(self.local, generation_config=gen_cfg)
            lres = await local_sys.run(task)
            elapsed = (time.perf_counter() - started) * 1000.0
            econ = compute_run_economics(
                task=task,
                trace=lres.trace,
                cloud_client=self.cloud,
                total_elapsed_ms=elapsed,
            )
            await emit_simple(
                "local_only",
                "failed" if lres.error else "completed",
                lres.error or f"Local-only completed in {elapsed:.0f} ms.",
                ExecutionTier.LOCAL,
            )
            result = HarnessRunResult(
                run_id=run_id,
                mode="local_only",
                question=task.question,
                cloud_model=self.cloud.model,
                local_model=self.local.model,
                documents_meta=docs_meta,
                answer=lres.answer,
                citations=lres.citations,
                trace=lres.trace,
                economics=econ,
                status="failed" if lres.error else "completed",
                error=lres.error,
            )
        else:
            await emit_simple(
                "cloud_only",
                "started",
                f"Sending full corpus directly to SOTA cloud model ({self.cloud.model})...",
                ExecutionTier.CLOUD,
            )
            cloud_sys = cloud_only_typed(self.cloud, generation_config=gen_cfg)
            cres = await cloud_sys.run(task)
            elapsed = (time.perf_counter() - started) * 1000.0
            econ = compute_run_economics(
                task=task,
                trace=cres.trace,
                cloud_client=self.cloud,
                total_elapsed_ms=elapsed,
            )
            await emit_simple(
                "cloud_only",
                "failed" if cres.error else "completed",
                cres.error or f"Cloud-only completed in {elapsed:.0f} ms.",
                ExecutionTier.CLOUD,
            )
            result = HarnessRunResult(
                run_id=run_id,
                mode="cloud_only",
                question=task.question,
                cloud_model=self.cloud.model,
                local_model=self.local.model,
                documents_meta=docs_meta,
                answer=cres.answer,
                citations=cres.citations,
                trace=cres.trace,
                economics=econ,
                status="failed" if cres.error else "completed",
                error=cres.error,
            )

        if persist:
            self.store.save(result)
        return result

    def run_sync(
        self,
        question: str,
        *,
        documents: Sequence[Document] | None = None,
        files: Sequence[str | Path] | None = None,
        texts: Sequence[str] | None = None,
        mode: ExecutionMode | None = None,
        policy: AdaptivePolicy | None = None,
        on_event: EventCallback | None = None,
        persist: bool = True,
    ) -> HarnessRunResult:
        """Synchronous convenience wrapper around :meth:`run`."""
        return asyncio.run(
            self.run(
                question,
                documents=documents,
                files=files,
                texts=texts,
                mode=mode,
                policy=policy,
                on_event=on_event,
                persist=persist,
            )
        )

    async def compare(
        self,
        question: str,
        *,
        documents: Sequence[Document] | None = None,
        files: Sequence[str | Path] | None = None,
        texts: Sequence[str] | None = None,
        modes: Sequence[ExecutionMode] = ("adaptive", "local_only", "cloud_only"),
        policy: AdaptivePolicy | None = None,
        persist: bool = True,
    ) -> list[HarnessRunResult]:
        """Run the same question and documents across multiple execution modes side-by-side."""
        resolved = self._resolve_documents(documents=documents, files=files, texts=texts)
        results = await asyncio.gather(
            *(
                self.run(
                    question,
                    documents=resolved,
                    mode=m,
                    policy=policy,
                    persist=persist,
                )
                for m in modes
            )
        )
        return list(results)

    @staticmethod
    def _resolve_documents(
        *,
        documents: Sequence[Document] | None,
        files: Sequence[str | Path] | None,
        texts: Sequence[str] | None,
    ) -> list[Document]:
        collected: list[Document] = []
        if documents:
            collected.extend(documents)
        if files:
            collected.extend(load_documents_from_paths(list(files)))
        if texts:
            collected.extend(documents_from_texts(list(texts)))
        if not collected:
            raise ValueError("Provide at least one document via documents=, files=, or texts=")
        # Ensure unique document IDs across mixed sources
        seen: set[str] = set()
        deduped: list[Document] = []
        for doc in collected:
            doc_id = doc.document_id
            idx = 2
            while doc_id in seen:
                doc_id = f"{doc.document_id}-{idx}"
                idx += 1
            seen.add(doc_id)
            if doc_id != doc.document_id:
                doc = doc.model_copy(update={"document_id": doc_id})
            deduped.append(doc)
        return deduped
