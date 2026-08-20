"""Deterministic cloud supervisor used to isolate real local-worker behavior."""

from __future__ import annotations

import json
from typing import Any

from colmo.harness.adapters.base import GenerationConfig, LLMResponse, Message
from colmo.harness.adapters.mock import DeterministicMockAdapter, MockCall


class StaticSupervisorMockAdapter(DeterministicMockAdapter):
    """Plan statically and synthesize by echoing the best validated local finding.

    Direct baseline answers remain explicitly scripted. Static-COLMo synthesis
    never reads reference answers; it operates only on the local findings that
    the orchestration system includes in its prompt.
    """

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        cache_namespace: str = "",
        max_tokens: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        del cache_namespace
        joined = "\n".join(message.content for message in messages)
        config = GenerationConfig(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            seed=seed,
            response_format=response_format,
        )
        request_bytes, request_sha256 = self._request_metadata(messages, config)

        if "Decompose the question" in joined:
            matched_key = "static-plan"
            content = json.dumps(
                {
                    "subtasks": [
                        {
                            "subtask_id": "evidence-1",
                            "instruction": "Answer the question and quote the strongest exact evidence.",
                            "document_ids": [],
                        }
                    ]
                }
            )
        elif "Local findings:" in joined:
            matched_key = "static-synthesis"
            findings_text = joined.split("Local findings:", 1)[1].strip()
            findings = json.loads(findings_text)
            usable = [finding for finding in findings if finding.get("answer")]
            best = max(usable, key=lambda item: float(item.get("confidence", 0.0))) if usable else None
            content = json.dumps(
                {
                    "answer": best.get("answer", "No answer produced.") if best else "No answer produced.",
                    "citations": best.get("citations", []) if best else [],
                }
            )
        else:
            selected_key, selected = self._select_response(joined)
            matched_key = selected_key or "default"
            content = selected

        self.calls.append(MockCall(tuple(messages), config, matched_key))
        return LLMResponse(
            content=content,
            input_tokens=sum(self._token_count(message.content) for message in messages),
            output_tokens=self._token_count(content),
            latency_ms=self.latency_ms,
            model=self.model,
            requested_model=self.model,
            served_model=self.model,
            provider=self.provider,
            request_bytes=request_bytes,
            request_sha256=request_sha256,
            raw={"mock": True, "matched_key": matched_key},
        )
