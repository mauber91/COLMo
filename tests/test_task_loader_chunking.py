import pytest

from colmo.config import ChunkingConfig
from colmo.data.chunking import chunk_documents
from colmo.data.tasks import TaskLoader
from colmo.schemas import Document, TaskSplit


def test_task_loader_is_sorted_and_strips_grading_labels():
    loader = TaskLoader(
        "tests/fixtures/phase1_tasks.jsonl",
        "tests/fixtures/phase1_manifest.json",
    )
    tasks = loader.load_split(TaskSplit.DEVELOPMENT)
    assert [task.task_id for task in tasks] == sorted(task.task_id for task in tasks)
    assert all(task.reference_answer is None and task.evidence is None for task in tasks)

    grading_tasks = loader.load_split("development", for_inference=False)
    assert all(task.reference_answer for task in grading_tasks)


def test_frozen_test_requires_explicit_access():
    loader = TaskLoader(
        "tests/fixtures/phase1_tasks.jsonl",
        "tests/fixtures/phase1_manifest.json",
    )
    with pytest.raises(PermissionError):
        loader.load_split("test")
    assert loader.load_split("test", allow_frozen_test=True) == []


def test_fixed_token_chunking_records_ranges_and_overlap():
    document = Document(document_id="doc", section_id="methods", text="token " * 40)
    config = ChunkingConfig(chunk_size_tokens=12, overlap_tokens=3)
    chunks = chunk_documents([document], config)
    assert len(chunks) > 1
    assert all(chunk.document_id == "doc" for chunk in chunks)
    assert all(chunk.section_id == "methods" for chunk in chunks)
    assert all(chunk.token_count <= 12 for chunk in chunks)
    assert chunks[1].start_token == chunks[0].end_token - 3


def test_section_chunking_preserves_whole_document():
    document = Document(document_id="doc", text="one complete section")
    chunks = chunk_documents([document], ChunkingConfig(strategy="section"))
    assert len(chunks) == 1
    assert chunks[0].text == document.text
