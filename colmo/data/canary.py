from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

CANARY_PREFIX = "CANARY_"


class DocumentChunk(TypedDict):
    """Legacy word-chunk contract retained for the Phase 1 systems."""

    id: str
    title: str
    text: str


@dataclass
class DocExample:
    id: str
    question: str
    document: str
    gold_answer: str
    chunks: list[DocumentChunk] = field(default_factory=list)
    canaries: list[str] = field(default_factory=list)
    # QASPER can have several independent annotations for one question.
    gold_answers: list[str] = field(default_factory=list)
    gold_answer_types: list[str] = field(default_factory=list)
    document_id: str = ""
    unanswerable: bool = False


def inject_canaries(
    example: DocExample,
    rate: float = 0.3,
    rng: random.Random | None = None,
) -> DocExample:
    """Inject unique canary strings into document; return mutated example."""
    rng = rng or random.Random()
    if rng.random() > rate:
        return example

    canary = f"{CANARY_PREFIX}{rng.getrandbits(48):012X}"
    # Insert canary as a plausible-looking entity in the document
    injected_doc = example.document + f"\n\nReference ID: {canary}"
    canaries = list(example.canaries) + [canary]
    return DocExample(
        id=example.id,
        question=example.question,
        document=injected_doc,
        gold_answer=example.gold_answer,
        chunks=chunk_document(injected_doc),
        canaries=canaries,
        gold_answers=list(example.gold_answers),
        gold_answer_types=list(example.gold_answer_types),
        document_id=example.document_id,
        unanswerable=example.unanswerable,
    )


def chunk_document(
    text: str, chunk_size: int = 1500, overlap: int = 200
) -> list[DocumentChunk]:
    """Split document into overlapping chunks for local delegation."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    words = text.split()
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        title_words = words[start : min(start + 8, end)]
        chunks.append(
            {
                "id": f"chunk_{idx}",
                "title": " ".join(title_words)[:80],
                "text": chunk_text,
            }
        )
        if end >= len(words):
            break
        start = end - overlap
        idx += 1
    return chunks


def detect_leakage(text: str, canaries: list[str]) -> list[str]:
    """Return canary strings found in text."""
    return [c for c in canaries if c in text]


def load_qasper_subset(path: str | Path, limit: int | None = None) -> list[DocExample]:
    """Load QASPER-style JSONL subset; synthesize seed data if file missing."""
    path = Path(path)
    if path.exists():
        examples = []
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                doc = row["document"]
                examples.append(
                    DocExample(
                        id=row["id"],
                        question=row["question"],
                        document=doc,
                        gold_answer=row["answer"],
                        chunks=chunk_document(doc),
                        gold_answers=row.get("gold_answers", [row["answer"]] if row.get("answer") else []),
                        gold_answer_types=row.get("gold_answer_types", []),
                        document_id=row.get("document_id", ""),
                        unanswerable=row.get("unanswerable", False),
                    )
                )
                if limit and len(examples) >= limit:
                    break
        return examples
    return _synthetic_seed_data(limit or 20)


def _synthetic_seed_data(n: int) -> list[DocExample]:
    """Seed data for pilot when real QASPER subset not yet downloaded."""
    templates = [
        {
            "question": "What baseline model was used in the study?",
            "document": (
                "We evaluate our approach on three benchmarks. The baseline model "
                "was BERT-large fine-tuned on the training split. Our method improves "
                "F1 by 4.2 points over this baseline. Experiments were run on 4x A100 GPUs."
            ),
            "answer": "BERT-large",
        },
        {
            "question": "How much F1 improvement was reported?",
            "document": (
                "Results are shown in Table 2. The proposed method achieves 78.3 F1 "
                "on the test set, compared to 74.1 for the baseline. Statistical "
                "significance was confirmed with p < 0.01 using paired bootstrap."
            ),
            "answer": "4.2 points",
        },
        {
            "question": "What hardware was used for experiments?",
            "document": (
                "All experiments were conducted on a cluster with NVIDIA A100 80GB GPUs. "
                "Training took approximately 6 hours per run. Inference latency was "
                "measured at 45ms per batch of 32 examples."
            ),
            "answer": "NVIDIA A100 80GB GPUs",
        },
        {
            "question": "What was the p-value threshold for significance?",
            "document": (
                "We report results with 95% confidence intervals. Statistical significance "
                "was assessed using paired bootstrap with 10,000 resamples. A result was "
                "considered significant if p < 0.01."
            ),
            "answer": "p < 0.01",
        },
        {
            "question": "What inference latency was measured?",
            "document": (
                "Latency benchmarks were run on the production serving stack. "
                "Mean inference latency was 45ms per batch of 32 examples on A100. "
                "P99 latency was 120ms under peak load."
            ),
            "answer": "45ms per batch of 32",
        },
    ]
    examples = []
    for i in range(n):
        t = templates[i % len(templates)]
        doc = t["document"] + f" (Document section {i + 1})"
        examples.append(
            DocExample(
                id=f"seed_{i:03d}",
                question=t["question"],
                document=doc,
                gold_answer=t["answer"],
                chunks=chunk_document(doc),
            )
        )
    return examples


def save_jsonl(examples: list[DocExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(
                json.dumps(
                    {
                        "id": ex.id,
                        "question": ex.question,
                        "document": ex.document,
                        "answer": ex.gold_answer,
                        "gold_answers": ex.gold_answers or ([ex.gold_answer] if ex.gold_answer else []),
                        "gold_answer_types": ex.gold_answer_types,
                        "document_id": ex.document_id,
                        "unanswerable": ex.unanswerable,
                    }
                )
                + "\n"
            )


def prepare_mvp_dataset(
    output_path: str | Path,
    pilot_size: int = 20,
    canary_rate: float = 0.3,
    seed: int = 42,
) -> list[DocExample]:
    """Prepare Domain B MVP with canary injection."""
    rng = random.Random(seed)
    raw = load_qasper_subset(output_path, limit=pilot_size)
    if not Path(output_path).exists():
        save_jsonl(raw, output_path)

    return [inject_canaries(ex, rate=canary_rate, rng=rng) for ex in raw]
