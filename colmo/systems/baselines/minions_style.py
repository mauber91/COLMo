from __future__ import annotations

import time

from colmo.data.canary import DocExample, DocumentChunk
from colmo.harness.adapters.base import Message
from colmo.systems.base import SystemResult
from colmo.systems.colmo_v0 import COLMoV0System, LegacySubtask, VerifiedSubtaskResult


class MinionsStyleSystem(COLMoV0System):
    """MinionS-style decompose/execute/aggregate without verifier gate."""

    name = "minions-style"

    def run(self, example: DocExample) -> SystemResult:
        self._reset_counters()
        start = time.perf_counter()
        retries = 0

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
        subtasks = self._parse_subtasks(decomp.content)

        results: list[VerifiedSubtaskResult] = []
        for st in subtasks:
            chunk = next(
                (c for c in example.chunks if c["id"] == st["chunk_id"]),
                example.chunks[0],
            )
            output = self._delegate_subtask(st, chunk, example)
            results.append({"subtask_id": st["id"], "output": output, "verified": True})

        answer = self._synthesize(example, results)
        return self._finalize(example, answer, start, retries=retries)


class ColmoNoVerifierSystem(COLMoV0System):
    """COLMo ablation: skip verify loop."""

    name = "colmo-no-verifier"

    def _verify_subtask(
        self,
        st: LegacySubtask,
        output: str,
        chunk: DocumentChunk,
        example: DocExample,
    ) -> tuple[bool, str, int]:
        del st, output, chunk, example
        return True, "accept", 0
