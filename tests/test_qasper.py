"""Tests for QASPER dataset preparation."""

from colmo.data.qasper import extract_gold_answer, iter_qasper_examples, paper_to_document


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
    assert examples[0].chunks
