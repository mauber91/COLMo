from __future__ import annotations

import time

from colmo.harness.adapters.base import Message
from colmo.systems.base import BaseSystem


class CloudMiniWorkersSystem(BaseSystem):
    """Frontier decomposes; cloud-mini executes subtasks (privacy control)."""

    name = "cloud-mini-workers"

    def __init__(self, cloud, local, cloud_mini, prompts, logger, temperature=0.0):
        super().__init__(cloud, local, prompts, logger, temperature)
        self.cloud_mini = cloud_mini

    def run(self, example):
        self._reset_counters()
        start = time.perf_counter()

        chunk_titles = ", ".join(c["title"] for c in example.chunks)
        decompose_prompt = self.prompts.render(
            "decompose",
            question=example.question,
            num_chunks=len(example.chunks),
            chunk_titles=chunk_titles,
        )
        decomp = self._cloud_call(
            "decompose",
            [Message("user", decompose_prompt)],
            example_id=example.id,
            source_texts=[chunk_titles],
            canaries=example.canaries,
        )
        subtasks = self._parse_json(decomp.content).get("subtasks", [])

        results = []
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
            answer = self._parse_json(synth.content).get("answer", synth.content)
        except (ValueError, TypeError, AttributeError, IndexError):
            answer = synth.content
        return self._finalize(example, answer, start)
