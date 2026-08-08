from __future__ import annotations

import time

from colmo.data.canary import DocExample
from colmo.harness.adapters.base import Message
from colmo.systems.base import BaseSystem, SystemResult


class NaivePreprocessSystem(BaseSystem):
    name = "naive-preprocess"

    def run(self, example: DocExample) -> SystemResult:
        self._reset_counters()
        start = time.perf_counter()

        redact_prompt = self.prompts.render("redact", document=example.document)
        local_resp = self._local_call(
            "redact", [Message("user", redact_prompt)], example_id=example.id
        )

        summary = local_resp.content
        cloud_prompt = self.prompts.render(
            "cloud_only",
            question=example.question,
            document=summary,
        )
        cloud_resp = self._cloud_call(
            "answer",
            [Message("user", cloud_prompt)],
            example_id=example.id,
            source_texts=[summary],
            canaries=example.canaries,
        )
        return self._finalize(example, cloud_resp.content.strip(), start)
