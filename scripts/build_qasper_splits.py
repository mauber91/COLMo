"""Build a paper-disjoint QASPER split manifest from normalized task JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from colmo.data.splits import (
    build_qasper_split_manifest,
    normalize_split_input_row,
    write_split_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, help="Normalized QASPER task JSONL")
    parser.add_argument("output", type=Path, help="Output manifest JSON")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--preprocessing-version", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frozen-test-manifest", type=Path)
    args = parser.parse_args()
    tasks = [
        normalize_split_input_row(json.loads(line))
        for line in args.tasks.read_text().splitlines()
        if line.strip()
    ]
    manifest = build_qasper_split_manifest(
        tasks,
        dataset_version=args.dataset_version,
        preprocessing_version=args.preprocessing_version,
        seed=args.seed,
        frozen_test_manifest=args.frozen_test_manifest,
    )
    write_split_manifest(manifest, args.output)


if __name__ == "__main__":
    main()
