from __future__ import annotations

import time

from colmo.data.canary import DocExample
from colmo.harness.adapters.base import Message
from colmo.systems.base import BaseSystem, SystemResult


class CloudOnlySystem(BaseSystem):
    name = "cloud-only"

    def run(self, example: DocExample) -> SystemResult:
        self._reset_counters()
        start = time.perf_counter()
        prompt = self.prompts.render(
            "cloud_only",
            question=example.question,
            document=example.document,
        )
        resp = self._cloud_call(
            "answer",
            [Message("user", prompt)],
            example_id=example.id,
            boundary_bytes=len(example.document.encode()),
            canaries_sent=example.canaries,
        )
        return self._finalize(example, resp.content.strip(), start)


class LocalOnlySystem(BaseSystem):
    name = "local-only"

    def run(self, example: DocExample) -> SystemResult:
        self._reset_counters()
        start = time.perf_counter()
        prompt = self.prompts.render(
            "cloud_only",
            question=example.question,
            document=example.document,
        )
        resp = self._local_call("answer", [Message("user", prompt)], example_id=example.id)
        return self._finalize(example, resp.content.strip(), start)
