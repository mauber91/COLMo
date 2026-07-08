from __future__ import annotations

import json
import random
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterator
from urllib.request import urlretrieve

from colmo.data.canary import DocExample, chunk_document, save_jsonl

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


def iter_qasper_examples(papers: dict[str, Any]) -> Iterator[DocExample]:
    """Yield one DocExample per answerable question in the QASPER dev papers dict."""
    for paper_id, paper in papers.items():
        document = paper_to_document(paper)
        if not document.strip():
            continue

        for qa in paper.get("qas", []):
            question = (qa.get("question") or "").strip()
            question_id = qa.get("question_id") or "unknown"
            if not question:
                continue

            gold = None
            for annotation in qa.get("answers", []):
                gold = extract_gold_answer(annotation)
                if gold:
                    break
            if not gold:
                continue

            yield DocExample(
                id=f"{paper_id}_{question_id}",
                question=question,
                document=document,
                gold_answer=gold,
                chunks=chunk_document(document),
            )


def build_qasper_subset(
    output_path: str | Path,
    size: int = 150,
    seed: int = 42,
    cache_dir: str | Path = ".cache/qasper",
    min_document_words: int = 100,
) -> list[DocExample]:
    """Download QASPER dev, sample `size` answerable examples, and write JSONL."""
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
