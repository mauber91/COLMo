import asyncio
import hashlib
import json

import httpx

from colmo.harness.adapters.local import LocalAdapter
from colmo.harness.adapters.mock import DeterministicMockAdapter
from colmo.harness.adapters.static_supervisor import StaticSupervisorMockAdapter
from colmo.schemas import Document, Task
from colmo.systems.static_colmo import StaticCOLMoSystem


def _task() -> Task:
    return Task(
        task_id="task",
        question="What model was used?",
        documents=[
            Document(
                document_id="paper",
                text="Private preamble. The baseline model was BERT-large. Private appendix.",
            )
        ],
    )


def test_static_colmo_keeps_full_document_local_and_validates_citations():
    cloud = StaticSupervisorMockAdapter("cloud")
    local = DeterministicMockAdapter(
        "local",
        default_response=json.dumps(
            {
                "answer": "BERT-large",
                "confidence": 0.95,
                "citations": [
                    {
                        "document_id": "paper",
                        "chunk_id": "paper:root:chunk-0000",
                        "evidence_text": "The baseline model was BERT-large.",
                    }
                ],
            }
        ),
    )
    result = asyncio.run(StaticCOLMoSystem(cloud, local).run(_task()))
    assert result.error is None
    assert result.answer == "BERT-large"
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == "paper:root:chunk-0000"
    assert _task().documents[0].text in local.calls[0].messages[0].content
    assert all(_task().documents[0].text not in call.messages[0].content for call in cloud.calls)
    cloud_events = [event for event in result.trace if event.tier.value == "cloud"]
    assert all(event.payload["full_source_document_ids_sent"] == [] for event in cloud_events)
    assert all(event.payload["full_source_bytes_sent"] == 0 for event in cloud_events)
    assert all(len(event.payload["request_sha256"]) == 64 for event in cloud_events)


def test_static_colmo_rejects_document_only_citation_without_chunk_id():
    cloud = StaticSupervisorMockAdapter("cloud")
    local = DeterministicMockAdapter(
        "local",
        default_response=json.dumps(
            {
                "answer": "BERT-large",
                "confidence": 0.95,
                "citations": [
                    {
                        "document_id": "paper",
                        "evidence_text": "The baseline model was BERT-large.",
                    }
                ],
            }
        ),
    )

    result = asyncio.run(StaticCOLMoSystem(cloud, local).run(_task()))

    assert result.error == "no valid source-cited local evidence"


def test_static_colmo_normalizes_unambiguous_chunk_suffix():
    cloud = StaticSupervisorMockAdapter("cloud")
    local = DeterministicMockAdapter(
        "local",
        default_response=json.dumps(
            {
                "answer": "BERT-large",
                "confidence": 0.95,
                "citations": [
                    {
                        "document_id": "paper",
                        "chunk_id": "chunk-0000",
                        "evidence_text": "The baseline model was BERT-large.",
                    }
                ],
            }
        ),
    )

    result = asyncio.run(StaticCOLMoSystem(cloud, local).run(_task()))

    assert result.error is None
    assert result.citations[0].chunk_id == "paper:root:chunk-0000"


def test_static_colmo_rejects_uncited_local_answer():
    cloud = StaticSupervisorMockAdapter("cloud")
    local = DeterministicMockAdapter(
        "local",
        default_response=json.dumps({"answer": "BERT-large", "confidence": 0.9, "citations": []}),
    )
    result = asyncio.run(StaticCOLMoSystem(cloud, local).run(_task()))
    assert result.error == "no valid source-cited local evidence"


def test_static_colmo_retains_failed_local_attempt_as_model_event() -> None:
    transmitted = b""

    def timeout(request: httpx.Request) -> httpx.Response:
        nonlocal transmitted
        transmitted = request.content
        raise httpx.ReadTimeout("worker timed out", request=request)

    times = iter((20.0, 21.5))
    cloud = StaticSupervisorMockAdapter("cloud")
    local = LocalAdapter(
        "local",
        "http://local.test/v1",
        gpu_hour_cost=3600.0,
        transport=httpx.MockTransport(timeout),
        clock=lambda: next(times),
    )

    result = asyncio.run(StaticCOLMoSystem(cloud, local).run(_task()))

    assert result.error and "worker timed out" in result.error
    local_events = [event for event in result.trace if event.tier.value == "local"]
    assert len(local_events) == 1
    event = local_events[0]
    assert event.latency_ms == 1500.0
    assert event.estimated_cost_usd == 1.5
    assert event.payload["cost_estimate_complete"] is True
    assert event.payload["failure_kind"] == "timeout"
    assert event.payload["request_bytes"] == len(transmitted)
    assert event.payload["request_sha256"] == hashlib.sha256(transmitted).hexdigest()
    assert event.payload["full_source_document_ids_sent"] == ["paper"]
