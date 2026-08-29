"""Run the legacy seven-system v0 pilot.

Current Phase 2 evidence uses the typed ``colmo phase2-run`` path. This script
delegates to ``colmo.v0_pilot`` for the Week-2 Domain B pilot.
"""

from __future__ import annotations

import argparse

from colmo.v0_pilot import run_v0_pilot

SYSTEMS = [
    "cloud-only",
    "local-only",
    "naive-preprocess",
    "cloud-mini-workers",
    "minions-style",
    "colmo-v0",
    "colmo-no-verifier",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="COLMo legacy Domain B pilot")
    parser.add_argument("--config", default="configs/experiments/v0-domain-b-pilot.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Mock LLM responses")
    parser.add_argument("--systems", nargs="*", default=SYSTEMS)
    parser.add_argument("--limit", type=int, default=None, help="Max examples to run")
    parser.add_argument("--output", default="experiments/v0-domain-b-pilot")
    args = parser.parse_args()

    artifact = run_v0_pilot(
        config_path=args.config,
        output_dir=args.output,
        systems=args.systems,
        dry_run=args.dry_run,
        limit=args.limit,
    )
    print(f"Wrote {args.output}/results.json ({artifact['pilot_size']} examples)")


if __name__ == "__main__":
    main()
