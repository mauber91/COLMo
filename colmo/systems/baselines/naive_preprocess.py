from __future__ import annotations

import time

from colmo.harness.adapters.base import Message
from colmo.systems.base import BaseSystem


class NaivePreprocessSystem(BaseSystem):
    name = "naive-preprocess"

    def run(self, example):
        self._reset_counters()
        start = time.perf_counter()

        redact_prompt = self.prompts.render("redact", document=example.document)
        local_resp = self._local_call(
            "redact", [Message("user", redact_prompt)], example_id=example.id
        )

        summary = local_resp.content
        boundary, _ = self._track_boundary(summary, example.canaries)
        cloud_prompt = self.prompts.render(
            "cloud_only",
            question=example.question,
            document=summary,
        )
        cloud_resp = self._cloud_call(
            "answer",
            [Message("user", cloud_prompt)],
            example_id=example.id,
            boundary_bytes=boundary,
            canaries_sent=example.canaries,
        )
        return self._finalize(example, cloud_resp.content.strip(), start)
