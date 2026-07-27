"""Tests for QASPER dataset preparation."""

from colmo.data.canary import DocExample, load_qasper_subset, save_jsonl
from colmo.data.qasper import (
    classify_answer,
    extract_gold_answer,
    extract_gold_answers,
    iter_qasper_examples,
    iter_qasper_tasks,
    paper_to_document,
)
from colmo.metrics import multi_gold_exact_match, multi_gold_token_f1


def test_paper_to_document():
    paper = {
        "title": "My Paper",
        "abstract": "An abstract.",
        "full_text": [
            {"section_name": "Introduction", "paragraphs": ["First paragraph.", "Second paragraph."]},
        ],
    }
    doc = paper_to_document(paper)
    assert "My Paper" in doc
    assert "Introduction" in doc
    assert "First paragraph." in doc


def test_extract_gold_answer_prefers_free_form():
    ann = {
        "answer": {
            "unanswerable": False,
            "free_form_answer": "BERT-large",
            "extractive_spans": ["ignored"],
        }
    }
    assert extract_gold_answer(ann) == "BERT-large"


def test_extract_gold_answer_skips_bibref_spans():
    ann = {
        "answer": {
            "unanswerable": False,
            "free_form_answer": "",
            "extractive_spans": ["BIBREF19", "actual answer span"],
        }
    }
    assert extract_gold_answer(ann) == "actual answer span"


def test_extract_gold_answer_yes_no():
    assert extract_gold_answer({"answer": {"unanswerable": False, "yes_no": True}}) == "yes"
    assert extract_gold_answer({"answer": {"unanswerable": False, "yes_no": False}}) == "no"


def test_answer_kind_and_multi_gold_metrics():
    assert classify_answer({"answer": {"unanswerable": True}}) == "unanswerable"
    assert extract_gold_answers({"answer": {"yes_no": True}}) == ("yes", "yes_no")
    assert multi_gold_token_f1("alternate wording", ["wrong", "alternate wording"]) == 1.0
    assert multi_gold_exact_match("", []) == 1.0


def test_iter_qasper_examples():
    papers = {
        "paper1": {
            "title": "T",
            "abstract": "A " * 50,
            "full_text": [{"section_name": "S", "paragraphs": ["P " * 50]}],
            "qas": [
                {
                    "question": "What model?",
                    "question_id": "q1",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "free_form_answer": "BERT",
                            }
                        }
                    ],
                }
            ],
        }
    }
    examples = list(iter_qasper_examples(papers))
    assert len(examples) == 1
    assert examples[0].id == "paper1_q1"
    assert examples[0].gold_answer == "BERT"
    assert examples[0].gold_answers == ["BERT"]
    assert examples[0].document_id == "paper1"
    assert examples[0].chunks


def test_iter_qasper_examples_preserves_multiple_and_unanswerable():
    papers = {
        "paper1": {
            "title": "T",
            "abstract": "A " * 50,
            "qas": [
                {
                    "question": "Which answer?",
                    "question_id": "q1",
                    "answers": [
                        {"answer": {"unanswerable": False, "free_form_answer": "first"}},
                        {"answer": {"unanswerable": False, "free_form_answer": "second"}},
                    ],
                },
                {
                    "question": "Can this be answered?",
                    "question_id": "q2",
                    "answers": [{"answer": {"unanswerable": True}}],
                },
            ],
        }
    }
    examples = list(iter_qasper_examples(papers))
    assert len(examples) == 2
    assert examples[0].gold_answers == ["first", "second"]
    assert examples[0].gold_answer_types == ["free_form", "free_form"]
    assert examples[1].unanswerable is True
    assert examples[1].gold_answers == []


def test_qasper_subset_round_trips_annotation_metadata(tmp_path):
    source = DocExample(
        id="p_q",
        question="q",
        document="document",
        gold_answer="first",
        gold_answers=["first", "second"],
        gold_answer_types=["free_form", "free_form"],
        document_id="p",
    )
    path = tmp_path / "subset.jsonl"
    save_jsonl([source], path)
    loaded = load_qasper_subset(path)
    assert loaded[0].gold_answers == ["first", "second"]
    assert loaded[0].gold_answer_types == ["free_form", "free_form"]
    assert loaded[0].document_id == "p"


def test_normalized_qasper_task_preserves_evidence():
    papers = {
        "paper1": {
            "title": "T",
            "abstract": "The answer is BERT.",
            "qas": [
                {
                    "question": "What is the answer?",
                    "question_id": "q1",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "free_form_answer": "BERT",
                                "highlighted_evidence": ["The answer is BERT."],
                            }
                        }
                    ],
                }
            ],
        }
    }
    task = next(iter_qasper_tasks(papers))
    assert task.reference_answer == ["BERT"]
    assert task.evidence and task.evidence[0].document_id == "paper1"
    assert task.evidence[0].start_char is not None
