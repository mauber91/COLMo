#!/usr/bin/env python3
"""Download QASPER dev split and write a frozen Domain B JSONL subset."""

from __future__ import annotations

import argparse
from pathlib import Path

from colmo.data.qasper import build_qasper_subset


def main():
    parser = argparse.ArgumentParser(description="Download and prepare QASPER subset for Domain B")
    parser.add_argument(
        "--output",
        default="data/domain_b/qasper_subset.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument("--size", type=int, default=150, help="Number of examples to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subset selection")
    parser.add_argument(
        "--min-words",
        type=int,
        default=100,
        help="Minimum document length in words",
    )
    parser.add_argument(
        "--cache-dir",
        default=".cache/qasper",
        help="Cache directory for downloaded QASPER JSON",
    )
    args = parser.parse_args()

    output = Path(args.output)
    examples = build_qasper_subset(
        output_path=output,
        size=args.size,
        seed=args.seed,
        cache_dir=args.cache_dir,
        min_document_words=args.min_words,
    )

    word_counts = [len(ex.document.split()) for ex in examples]
    print(f"Wrote {len(examples)} examples to {output}")
    print(f"  document words: min={min(word_counts)}, median={sorted(word_counts)[len(word_counts)//2]}, max={max(word_counts)}")
    print(f"  rows retain multi-gold annotations; pilot uses first 20; full run uses all {len(examples)}")


if __name__ == "__main__":
    main()
