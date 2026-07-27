from __future__ import annotations

import json
import random
import tarfile
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

from colmo.data.canary import DocExample, chunk_document, save_jsonl
from colmo.schemas import Document, EvidenceSpan, Task

QASPER_TRAIN_DEV_URL = (
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
)
QASPER_DEV_JSON = "qasper-dev-v0.3.json"


def download_qasper_dev(cache_dir: str | Path = ".cache/qasper") -> Path:
    """Download and cache QASPER dev split JSON from the official S3 release."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / QASPER_DEV_JSON
    if out_path.exists():
        return out_path

    with tempfile.TemporaryDirectory() as tmp:
        tgz_path = Path(tmp) / "qasper-train-dev.tgz"
        urlretrieve(QASPER_TRAIN_DEV_URL, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as archive:
            archive.extract(QASPER_DEV_JSON, path=tmp)
        Path(tmp, QASPER_DEV_JSON).replace(out_path)

    return out_path


def paper_to_document(paper: dict[str, Any]) -> str:
    """Flatten title, abstract, and section paragraphs into one document string."""
    parts: list[str] = []
    title = paper.get("title")
    abstract = paper.get("abstract")
    if title:
        parts.append(str(title))
    if abstract:
        parts.append(str(abstract))

    for section in paper.get("full_text", []):
        name = section.get("section_name")
        if name:
            parts.append(str(name))
        for paragraph in section.get("paragraphs", []):
            if paragraph and str(paragraph).strip():
                parts.append(str(paragraph))

    return "\n\n".join(parts)


def extract_gold_answer(annotation: dict[str, Any]) -> str | None:
    """Return a single string gold answer for an annotator, or None if unanswerable."""
    answer = annotation.get("answer", {})
    if answer.get("unanswerable"):
        return None

    free_form = (answer.get("free_form_answer") or "").strip()
    if free_form:
        return free_form

    spans = [
        span.strip()
        for span in answer.get("extractive_spans") or []
        if span
        and str(span).strip()
        and not str(span).startswith("BIBREF")
        and not str(span).startswith("TABREF")
        and not str(span).startswith("FIGREF")
    ]
    if spans:
        return "; ".join(spans)

    yes_no = answer.get("yes_no")
    if yes_no is True:
        return "yes"
    if yes_no is False:
        return "no"

    return None


def classify_answer(annotation: dict[str, Any]) -> str:
    """Return the QASPER answer kind for one annotation."""
    answer = annotation.get("answer", {})
    if answer.get("unanswerable"):
        return "unanswerable"
    if answer.get("free_form_answer"):
        return "free_form"
    if answer.get("extractive_spans"):
        return "extractive"
    if answer.get("yes_no") is not None:
        return "yes_no"
    return "unknown"


def extract_gold_answers(annotation: dict[str, Any]) -> tuple[str | None, str]:
    """Extract one annotation's answer and its answer kind."""
    return extract_gold_answer(annotation), classify_answer(annotation)


def iter_qasper_examples(papers: dict[str, Any]) -> Iterator[DocExample]:
    """Yield one DocExample per question, preserving all QASPER annotations."""
    for paper_id, paper in papers.items():
        document = paper_to_document(paper)
        if not document.strip():
            continue

        for qa in paper.get("qas", []):
            question = (qa.get("question") or "").strip()
            question_id = qa.get("question_id") or "unknown"
            if not question:
                continue

            gold_answers: list[str] = []
            answer_types: list[str] = []
            saw_unanswerable = False
            for annotation in qa.get("answers", []):
                gold, answer_type = extract_gold_answers(annotation)
                answer_types.append(answer_type)
                if answer_type == "unanswerable":
                    saw_unanswerable = True
                elif gold:
                    gold_answers.append(gold)

            # Keep unanswerable questions in the corpus. Empty gold_answers is
            # intentional and is handled by the multi-gold metrics.
            if not gold_answers and not saw_unanswerable:
                continue

            yield DocExample(
                id=f"{paper_id}_{question_id}",
                question=question,
                document=document,
                gold_answer=gold_answers[0] if gold_answers else "",
                chunks=chunk_document(document),
                gold_answers=gold_answers,
                gold_answer_types=answer_types,
                document_id=paper_id,
                unanswerable=not gold_answers and saw_unanswerable,
            )


def iter_qasper_tasks(papers: dict[str, Any]) -> Iterator[Task]:
    """Yield normalized tasks while retaining answer evidence for grading only."""
    for paper_id, paper in sorted(papers.items()):
        document_text = paper_to_document(paper)
        if not document_text.strip():
            continue
        document = Document(
            document_id=paper_id,
            title=paper.get("title") or None,
            text=document_text,
            metadata={"dataset": "qasper"},
        )
        for qa in sorted(paper.get("qas", []), key=lambda item: item.get("question_id", "")):
            question = (qa.get("question") or "").strip()
            question_id = qa.get("question_id") or "unknown"
            if not question:
                continue
            gold_answers: list[str] = []
            answer_types: list[str] = []
            evidence: list[EvidenceSpan] = []
            seen_evidence: set[str] = set()
            saw_unanswerable = False
            for annotation in qa.get("answers", []):
                gold, answer_type = extract_gold_answers(annotation)
                answer_types.append(answer_type)
                saw_unanswerable |= answer_type == "unanswerable"
                if gold:
                    gold_answers.append(gold)
                answer = annotation.get("answer", {})
                spans = answer.get("highlighted_evidence") or answer.get("evidence") or []
                for raw_span in spans:
                    span = str(raw_span).strip()
                    if not span or span in seen_evidence:
                        continue
                    seen_evidence.add(span)
                    start = document_text.find(span)
                    evidence.append(
                        EvidenceSpan(
                            document_id=paper_id,
                            text=span,
                            start_char=start if start >= 0 else None,
                            end_char=start + len(span) if start >= 0 else None,
                        )
                    )
            if not gold_answers and not saw_unanswerable:
                continue
            yield Task(
                task_id=f"{paper_id}_{question_id}",
                question=question,
                documents=[document],
                reference_answer=gold_answers or None,
                evidence=evidence or None,
                metadata={
                    "dataset": "qasper",
                    "document_id": paper_id,
                    "answer_types": answer_types,
                    "unanswerable": not gold_answers and saw_unanswerable,
                },
            )


def build_qasper_subset(
    output_path: str | Path,
    size: int = 150,
    seed: int = 42,
    cache_dir: str | Path = ".cache/qasper",
    min_document_words: int = 100,
) -> list[DocExample]:
    """Download QASPER dev, sample `size` questions, and write JSONL with all annotations."""
    dev_path = download_qasper_dev(cache_dir)
    with dev_path.open() as f:
        papers = json.load(f)

    candidates = [
        ex
        for ex in iter_qasper_examples(papers)
        if len(ex.document.split()) >= min_document_words
    ]
    if len(candidates) < size:
        raise ValueError(
            f"Only {len(candidates)} QASPER examples meet filters; requested {size}"
        )

    rng = random.Random(seed)
    subset = rng.sample(candidates, size)
    subset.sort(key=lambda ex: ex.id)

    save_jsonl(subset, output_path)
    return subset
