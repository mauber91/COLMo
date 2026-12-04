from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from colmo.harness.adapters.anthropic import AnthropicAdapter
from colmo.harness.adapters.base import (
    GenerationConfig,
    InvocationFailureKind,
    LLMResponse,
    Message,
    ModelInvocationError,
)
from colmo.harness.adapters.demo import DemoLocalWorkerAdapter, DemoSupervisorAdapter
from colmo.schemas import Document, ExecutionTier, OperationType, Task
from colmo.systems.adaptive_colmo import (
    AdaptiveCOLMoSystem,
    AdaptivePolicy,
    OrchestrationEvent,
)


class _ScriptedClient:
    """Deterministic async ModelClient returning scripted JSON responses."""

    def __init__(
        self,
        responses: list[str],
        *,
        model: str,
        provider: str,
        input_cost_per_1m: float = 3.0,
        output_cost_per_1m: float = 15.0,
        gpu_hour_cost: float = 0.0,
    ) -> None:
        self._responses = list(responses)
        self.model = model
        self.provider = provider
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.gpu_hour_cost = gpu_hour_cost
        self.calls: list[list[Message]] = []

    async def generate(self, messages: list[Message], config: GenerationConfig) -> LLMResponse:
        del config
        self.calls.append(messages)
        content = self._responses.pop(0)
        prompt_text = "\n".join(m.content for m in messages)
        return LLMResponse(
            content=content,
            input_tokens=max(10, len(prompt_text.split())),
            output_tokens=max(5, len(content.split())),
            latency_ms=40.0,
            model=self.model,
            requested_model=self.model,
            served_model=self.model,
            provider=self.provider,
            request_bytes=len(prompt_text.encode("utf-8")),
            request_sha256="a" * 64,
        )

    def estimate_cost(self, response: LLMResponse) -> float:
        if self.gpu_hour_cost > 0:
            return response.latency_ms / 3_600_000 * self.gpu_hour_cost
        return (
            response.input_tokens * self.input_cost_per_1m / 1_000_000
            + response.output_tokens * self.output_cost_per_1m / 1_000_000
        )


def _sample_task() -> Task:
    return Task(
        task_id="t-adaptive-1",
        question="What caused the outage and what was the financial impact?",
        documents=[
            Document(
                document_id="doc-root",
                title="Root Cause",
                text="Deployment v2.19.4 set REDIS_POOL_MAX=0 which exhausted NAT ephemeral ports within 6 minutes.",
            ),
            Document(
                document_id="doc-impact",
                title="Impact",
                text="Sixteen enterprise customers triggered SLA credits totaling $48,500 and total impact was $59,700.",
            ),
        ],
    )


@pytest.mark.anyio
async def test_adaptive_colmo_local_retry_recovers_from_bad_citation() -> None:
    task = _sample_task()
    cloud = _ScriptedClient(
        [
            # Plan
            json.dumps(
                {
                    "subtasks": [
                        {
                            "subtask_id": "s1",
                            "instruction": "Find the root cause",
                            "document_ids": ["doc-root"],
                        }
                    ]
                }
            ),
            # Synthesize (high confidence after retry -> skips cloud verification!)
            json.dumps(
                {
                    "answer": "Deployment v2.19.4 set REDIS_POOL_MAX=0, exhausting NAT ports.",
                    "citations": [
                        {"document_id": "doc-root", "chunk_id": "doc-root:root:chunk-0000"}
                    ],
                }
            ),
        ],
        model="claude-sonnet-4",
        provider="anthropic",
    )
    local = _ScriptedClient(
        [
            # Attempt 1: hallucinated evidence_text -> deterministic gate flags & retries locally
            json.dumps(
                {
                    "answer": "Redis crashed",
                    "confidence": 0.9,
                    "citations": [
                        {
                            "document_id": "doc-root",
                            "chunk_id": "doc-root:root:chunk-0000",
                            "evidence_text": "nonexistent fabricated quote",
                        }
                    ],
                }
            ),
            # Attempt 2 (retry): exact verbatim quote with high confidence
            json.dumps(
                {
                    "answer": "Deployment v2.19.4 set REDIS_POOL_MAX=0 and exhausted NAT ports.",
                    "confidence": 0.92,
                    "citations": [
                        {
                            "document_id": "doc-root",
                            "chunk_id": "doc-root:root:chunk-0000",
                            "evidence_text": "REDIS_POOL_MAX=0 which exhausted NAT ephemeral ports",
                        }
                    ],
                }
            ),
        ],
        model="qwen2.5:7b",
        provider="openai_compatible",
        gpu_hour_cost=0.5,
    )

    events: list[OrchestrationEvent] = []
    system = AdaptiveCOLMoSystem(
        cloud,
        local,
        policy=AdaptivePolicy(max_local_retries=1, max_escalations=1),
    )
    result = await system.run(task, on_event=events.append)

    assert result.error is None
    assert "REDIS_POOL_MAX=0" in result.answer
    assert len(result.subtask_outcomes) == 1
    assert result.subtask_outcomes[0].status == "retried_local"
    assert result.subtask_outcomes[0].retries == 1
    assert result.subtask_outcomes[0].escalated is False
    assert result.economics.retries == 1
    assert result.economics.escalations == 0
    # Cloud never saw raw source text during planning or synthesis
    assert result.economics.cloud_full_source_bytes_sent == 0
    assert any(ev.stage == "retry" for ev in events)


@pytest.mark.anyio
async def test_adaptive_colmo_semantic_verify_triggers_targeted_escalation() -> None:
    task = _sample_task()
    cloud = _ScriptedClient(
        [
            # Plan
            json.dumps(
                {
                    "subtasks": [
                        {
                            "subtask_id": "s1",
                            "instruction": "Find financial impact",
                            "document_ids": ["doc-impact"],
                        }
                    ]
                }
            ),
            # Semantic verification rejects vague local answer and requests escalate_chunk
            json.dumps(
                {
                    "accepted": False,
                    "support_score": 0.4,
                    "completeness_score": 0.3,
                    "contradiction_detected": False,
                    "reason": "Missed exact dollar amounts",
                    "action": "escalate_chunk",
                }
            ),
            # Targeted cloud escalation reads doc-impact chunk and extracts exact numbers
            json.dumps(
                {
                    "answer": "SLA credits totaled $48,500 and total financial impact was $59,700.",
                    "confidence": 0.96,
                    "citations": [
                        {
                            "document_id": "doc-impact",
                            "chunk_id": "doc-impact:root:chunk-0000",
                            "evidence_text": "SLA credits totaling $48,500 and total impact was $59,700.",
                        }
                    ],
                }
            ),
            # Final synthesis
            json.dumps(
                {
                    "answer": "Total impact was $59,700 including $48,500 in SLA credits.",
                    "citations": [
                        {"document_id": "doc-impact", "chunk_id": "doc-impact:root:chunk-0000"}
                    ],
                }
            ),
        ],
        model="claude-sonnet-4",
        provider="anthropic",
    )
    local = _ScriptedClient(
        [
            json.dumps(
                {
                    "answer": "There were some customer credits.",
                    "confidence": 0.55,
                    "citations": [
                        {
                            "document_id": "doc-impact",
                            "chunk_id": "doc-impact:root:chunk-0000",
                            "evidence_text": "Sixteen enterprise customers triggered SLA credits",
                        }
                    ],
                }
            )
        ],
        model="qwen2.5:7b",
        provider="openai_compatible",
        gpu_hour_cost=0.5,
    )

    system = AdaptiveCOLMoSystem(
        cloud,
        local,
        policy=AdaptivePolicy(
            confidence_threshold=0.65,
            semantic_verify_below=0.85,
            max_local_retries=1,
            max_escalations=2,
        ),
    )
    result = await system.run(task)

    assert result.error is None
    assert "$59,700" in result.answer
    assert result.subtask_outcomes[0].status == "escalated_cloud"
    assert result.subtask_outcomes[0].escalated is True
    assert result.economics.escalations == 1
    assert result.economics.semantic_verifications == 1
    assert any(
        ev.event_type is OperationType.ESCALATION and ev.tier is ExecutionTier.CLOUD
        for ev in result.trace
    )


@pytest.mark.anyio
async def test_demo_adapters_run_end_to_end_with_escalation_and_savings() -> None:
    task = _sample_task()
    cloud = DemoSupervisorAdapter(simulated_latency_ms=0.0)
    local = DemoLocalWorkerAdapter(simulated_latency_ms=0.0, simulate_imperfection=True)
    system = AdaptiveCOLMoSystem(cloud, local)

    result = await system.run(task)

    assert result.error is None
    assert result.answer
    assert len(result.citations) >= 1
    assert result.economics.local_calls >= 2
    assert result.economics.cloud_calls >= 2


@pytest.mark.anyio
async def test_anthropic_adapter_request_response_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "msg_123",
                "model": "claude-sonnet-4-20250514",
                "content": [{"type": "text", "text": '{"answer":"ok"}'}],
                "usage": {
                    "input_tokens": 120,
                    "cache_read_input_tokens": 30,
                    "output_tokens": 25,
                },
            },
        )

    adapter = AnthropicAdapter(
        model="claude-sonnet-4-20250514",
        transport=httpx.MockTransport(handler),
    )
    resp = await adapter.generate(
        [Message("system", "Be concise."), Message("user", "Return JSON.")],
        GenerationConfig(temperature=0.0, max_tokens=256),
    )

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["body"]["system"] == "Be concise."
    assert resp.content == '{"answer":"ok"}'
    assert resp.input_tokens == 150
    assert resp.cached_input_tokens == 30
    assert resp.output_tokens == 25
    assert adapter.estimate_cost(resp) > 0

    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    failing = AnthropicAdapter(transport=httpx.MockTransport(error_handler))
    with pytest.raises(ModelInvocationError) as exc_info:
        await failing.generate([Message("user", "hi")], GenerationConfig())
    assert exc_info.value.metadata.kind is InvocationFailureKind.HTTP_STATUS
