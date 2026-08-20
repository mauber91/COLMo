import asyncio
import hashlib
import json

import httpx

from colmo.harness.adapters.base import Message
from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.mock import DeterministicMockAdapter
from colmo.harness.adapters.static_supervisor import StaticSupervisorMockAdapter
from colmo.schemas import Document, Task
from colmo.systems.typed_baselines import cloud_only_typed, local_only_typed


def test_typed_baseline_emits_valid_citation_trace():
    task = Task(task_id="t", question="What?", documents=[Document(document_id="d", text="The answer is 42.")])
    client = DeterministicMockAdapter(
        "mock",
        default_response=json.dumps(
            {
                "answer": "42",
                "citations": [{"document_id": "d", "evidence_text": "The answer is 42."}],
            }
        ),
    )
    result = asyncio.run(cloud_only_typed(client).run(task))
    assert result.answer == "42"
    assert len(result.citations) == 1
    assert result.trace[0].structured_output_valid is True
    call = client.calls[0]
    serialized = client.serialize_payload(
        client.build_payload(
            list(call.messages),
            temperature=call.config.temperature,
            response_format=call.config.response_format,
            max_tokens=call.config.max_tokens,
            top_p=call.config.top_p,
            seed=call.config.seed,
        )
    )
    assert result.trace[0].payload["request_bytes"] == len(serialized)
    assert result.trace[0].payload["request_sha256"] == hashlib.sha256(serialized).hexdigest()


def test_typed_baseline_retains_failed_local_latency_cost_and_request() -> None:
    transmitted = b""

    def timeout(request: httpx.Request) -> httpx.Response:
        nonlocal transmitted
        transmitted = request.content
        raise httpx.ReadTimeout("worker timed out", request=request)

    times = iter((10.0, 12.0))
    client = LocalAdapter(
        "local",
        "http://local.test/v1",
        gpu_hour_cost=3600.0,
        transport=httpx.MockTransport(timeout),
        clock=lambda: next(times),
    )
    task = Task(
        task_id="failed",
        question="What?",
        documents=[Document(document_id="d", text="source text")],
    )

    result = asyncio.run(local_only_typed(client).run(task))

    assert result.error and "worker timed out" in result.error
    assert len(result.trace) == 1
    event = result.trace[0]
    assert event.tier.value == "local"
    assert event.latency_ms == 2000.0
    assert event.estimated_cost_usd == 2.0
    assert event.payload["cost_estimate_complete"] is True
    assert event.payload["failure_kind"] == "timeout"
    assert event.payload["requested_model"] == "local"
    assert event.payload["served_model"] is None
    assert event.payload["request_bytes"] == len(transmitted)
    assert event.payload["request_sha256"] == hashlib.sha256(transmitted).hexdigest()


def test_static_supervisor_synthesizes_from_local_findings():
    client = StaticSupervisorMockAdapter("mock")
    prompt = (
        'Local findings: [{"answer":"from local","confidence":0.9,'
        '"citations":[{"document_id":"d","evidence_text":"source"}]}]'
    )
    response = client.complete([Message("user", prompt)])
    assert json.loads(response.content)["answer"] == "from local"
