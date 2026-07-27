from __future__ import annotations

import time

from colmo.harness.adapters.base import Message
from colmo.systems.base import BaseSystem, SystemResult

# Static route: subtask type -> handler (v0 uses same delegate prompt for all)
ROUTE_TYPES = {"extract", "summarize", "compare", "classify"}


class COLMoV0System(BaseSystem):
    name = "colmo-v0"

    def __init__(self, cloud, local, prompts, logger, temperature=0.0, max_retries=2):
        super().__init__(cloud, local, prompts, logger, temperature)
        self.max_retries = max_retries

    def run(self, example) -> SystemResult:
        self._reset_counters()
        start = time.perf_counter()
        retries = 0
        escalations = 0

        # 1. Decompose (cloud — no raw doc)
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
        try:
            subtasks = self._parse_json(decomp.content).get("subtasks", [])
        except (ValueError, TypeError, AttributeError, IndexError) as e:
            return self._finalize(example, "", start, error=f"decompose parse error: {e}")

        # 2. Route + delegate + verify each subtask
        verified_results = []
        for st in subtasks:
            if st.get("type") not in ROUTE_TYPES:
                st["type"] = "extract"

            chunk = next(
                (c for c in example.chunks if c["id"] == st["chunk_id"]),
                example.chunks[0],
            )

            accepted = False
            output = ""
            for attempt in range(self.max_retries + 1):
                output = self._delegate_subtask(st, chunk, example)
                accept, action, _ = self._verify_subtask(st, output, chunk, example)

                if accept:
                    accepted = True
                    verified_results.append(
                        {"subtask_id": st["id"], "output": output, "verified": True}
                    )
                    break
                if action == "escalate":
                    escalations += 1
                    output = self._escalate_subtask(st, chunk, example)
                    verified_results.append(
                        {"subtask_id": st["id"], "output": output, "verified": True, "escalated": True}
                    )
                    accepted = True
                    break
                retries += 1

            if not accepted:
                verified_results.append(
                    {"subtask_id": st["id"], "output": output, "verified": False}
                )

        # 3. Synthesize
        answer = self._synthesize(example, verified_results)
        return self._finalize(
            example, answer, start, retries=retries, escalations=escalations
        )

    def _delegate_subtask(self, st: dict, chunk: dict, example) -> str:
        prompt = self.prompts.render(
            "delegate",
            subtask_type=st["type"],
            instruction=st["instruction"],
            chunk_id=chunk["id"],
            chunk_text=chunk["text"],
        )
        resp = self._local_call(
            "delegate",
            [Message("user", prompt)],
            example_id=example.id,
            subtask_id=st["id"],
        )
        return resp.content

    def _verify_subtask(self, st: dict, output: str, chunk: dict, example) -> tuple[bool, str, int]:
        try:
            parsed = self._parse_json(output)
            answer = parsed.get("answer", "")
            evidence = parsed.get("evidence", "")
        except (ValueError, TypeError, AttributeError, IndexError):
            return False, "retry", 0

        # Schema check
        if not answer:
            return False, "retry", 0

        excerpt = chunk["text"][:500]
        verify_prompt = self.prompts.render(
            "verify",
            instruction=st["instruction"],
            answer=answer,
            evidence=evidence,
            chunk_excerpt=excerpt,
        )
        verify_resp = self._cloud_call(
            "verify",
            [Message("user", verify_prompt)],
            example_id=example.id,
            subtask_id=st["id"],
            source_texts=[answer, evidence, excerpt],
            canaries=example.canaries,
        )

        try:
            verdict = self._parse_json(verify_resp.content)
            accept = verdict.get("accept", False)
            action = verdict.get("action", "retry")
        except (ValueError, TypeError, AttributeError, IndexError):
            # Evidence consistency fallback: check evidence in chunk
            accept = evidence.lower() in chunk["text"].lower() if evidence else False
            action = "accept" if accept else "retry"

        return accept, action, 0

    def _escalate_subtask(self, st: dict, chunk: dict, example) -> str:
        """Cloud handles subtask directly on filtered excerpt (escalation)."""
        prompt = self.prompts.render(
            "delegate",
            subtask_type=st["type"],
            instruction=st["instruction"],
            chunk_id=chunk["id"],
            chunk_text=chunk["text"][:2000],
        )
        resp = self._cloud_call(
            "escalate",
            [Message("user", prompt)],
            example_id=example.id,
            subtask_id=st["id"],
            source_texts=[chunk["text"][:2000]],
            canaries=example.canaries,
        )
        return resp.content

    def _synthesize(self, example, verified_results: list[dict]) -> str:
        results_text = "\n".join(
            f"[{r['subtask_id']}] {r['output']}" for r in verified_results
        )
        synth_prompt = self.prompts.render(
            "synthesize",
            question=example.question,
            verified_results=results_text,
        )
        synth = self._cloud_call(
            "synthesize",
            [Message("user", synth_prompt)],
            example_id=example.id,
            source_texts=[results_text],
            canaries=example.canaries,
        )
        try:
            return self._parse_json(synth.content).get("answer", synth.content)
        except (ValueError, TypeError, AttributeError, IndexError):
            return synth.content.strip()
