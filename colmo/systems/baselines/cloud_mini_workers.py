from __future__ import annotations

import time

from colmo.data.canary import DocExample
from colmo.harness.accounting import AccountingLogger
from colmo.harness.adapters.base import Message, SynchronousModelClient
from colmo.harness.prompts import PromptLoader
from colmo.systems.base import BaseSystem, SystemResult
from colmo.systems.colmo_v0 import normalize_legacy_subtasks


class CloudMiniWorkersSystem(BaseSystem):
    """Frontier decomposes; cheap cloud workers execute subtasks as a cost control."""

    name = "cloud-mini-workers"

    def __init__(
        self,
        cloud: SynchronousModelClient,
        local: SynchronousModelClient,
        cloud_mini: SynchronousModelClient,
        prompts: PromptLoader,
        logger: AccountingLogger,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(cloud, local, prompts, logger, temperature)
        self.cloud_mini = cloud_mini

    def run(self, example: DocExample) -> SystemResult:
        self._reset_counters()
        start = time.perf_counter()

        chunk_titles = ", ".join(c["title"] for c in example.chunks)
        decompose_prompt = self.prompts.render(
            "decompose",
            question=example.question,
            num_chunks=str(len(example.chunks)),
            chunk_titles=chunk_titles,
        )
        decomp = self._cloud_call(
            "decompose",
            [Message("user", decompose_prompt)],
            example_id=example.id,
            source_texts=[chunk_titles],
            canaries=example.canaries,
        )
        subtasks = normalize_legacy_subtasks(
            self._parse_json(decomp.content).get("subtasks", [])
        )

        results: list[str] = []
        for st in subtasks:
            chunk = next(
                (c for c in example.chunks if c["id"] == st["chunk_id"]),
                example.chunks[0],
            )
            delegate_prompt = self.prompts.render(
                "delegate",
                subtask_type=st["type"],
                instruction=st["instruction"],
                chunk_id=chunk["id"],
                chunk_text=chunk["text"],
            )
            mini_resp = self._cloud_call(
                "delegate-mini",
                [Message("user", delegate_prompt)],
                adapter=self.cloud_mini,
                source_texts=[chunk["text"]],
                canaries=example.canaries,
                example_id=example.id,
                subtask_id=st["id"],
            )
            results.append(f"[{st['id']}] {mini_resp.content}")

        synth_prompt = self.prompts.render(
            "synthesize",
            question=example.question,
            verified_results="\n".join(results),
        )
        results_text = "\n".join(results)
        synth = self._cloud_call(
            "synthesize",
            [Message("user", synth_prompt)],
            example_id=example.id,
            source_texts=[results_text],
            canaries=example.canaries,
        )
        try:
            answer = str(self._parse_json(synth.content).get("answer", synth.content))
        except (ValueError, TypeError, AttributeError, IndexError):
            answer = synth.content
        return self._finalize(example, answer, start)
