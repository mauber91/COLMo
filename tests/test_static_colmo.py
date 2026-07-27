import asyncio
import json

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
