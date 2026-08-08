"""Build the frozen, document-diverse QASPER development diagnostic pilot."""

from __future__ import annotations

import argparse
from pathlib import Path

from colmo.data.pilot import (
    load_qasper_source_tasks,
    select_development_pilot,
    write_pilot_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(".cache/qasper/qasper-dev-v0.3.json"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("configs/datasets/qasper-domain-b-splits-v1.json"),
    )
    parser.add_argument(
        "--tasks-output",
        type=Path,
        default=Path("data/domain_b/qasper-development-pilot-v1.jsonl"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("configs/datasets/qasper-development-pilot-v1.json"),
    )
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tasks = load_qasper_source_tasks(args.source)
    selected, manifest = select_development_pilot(
        tasks,
        split_manifest_path=args.split_manifest,
        source_path=args.source,
        size=args.size,
        seed=args.seed,
    )
    task_output, manifest_output = write_pilot_artifacts(
        selected,
        manifest,
        tasks_path=args.tasks_output,
        manifest_path=args.manifest_output,
    )
    print(
        f"Wrote {len(selected)} tasks from {len({item.document_id for item in manifest.tasks})} "
        f"documents to {task_output}"
    )
    print(f"Selection manifest: {manifest_output} ({manifest.manifest_sha256})")


if __name__ == "__main__":
    main()
