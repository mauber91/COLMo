import asyncio
import json

from colmo.harness.adapters.base import Message
from colmo.harness.adapters.mock import DeterministicMockAdapter
from colmo.harness.adapters.static_supervisor import StaticSupervisorMockAdapter
from colmo.schemas import Document, Task
from colmo.systems.typed_baselines import cloud_only_typed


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


def test_static_supervisor_synthesizes_from_local_findings():
    client = StaticSupervisorMockAdapter("mock")
    prompt = (
        'Local findings: [{"answer":"from local","confidence":0.9,'
        '"citations":[{"document_id":"d","evidence_text":"source"}]}]'
    )
    response = client.complete([Message("user", prompt)])
    assert json.loads(response.content)["answer"] == "from local"
