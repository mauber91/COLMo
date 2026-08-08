"""Run the legacy seven-system v0 pilot.

Current Phase 2 evidence uses the typed ``colmo phase2-smoke`` path. This
script is retained only to reproduce the pre-typed baselines during migration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from colmo.data.canary import prepare_mvp_dataset
from colmo.metrics import (
    canary_leakage_rate,
    multi_gold_exact_match,
    multi_gold_token_f1,
)
from colmo.runner import build_systems, load_config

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
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Mock LLM responses")
    parser.add_argument("--systems", nargs="*", default=SYSTEMS)
    parser.add_argument("--limit", type=int, default=None, help="Max examples to run (default: pilot_size)")
    parser.add_argument("--output", default="results/pilot_summary.json")
    args = parser.parse_args()

    config = load_config(args.config)
    exp = config.experiment
    data_cfg = config.data
    if not data_cfg.domain_b_path:
        raise ValueError("configuration requires data.domain_b_path")

    # Prepare dataset
    examples = prepare_mvp_dataset(
        output_path=data_cfg.domain_b_path,
        pilot_size=data_cfg.pilot_size or 20,
        canary_rate=data_cfg.canary_rate,
        seed=exp.seed,
    )
    if args.limit is not None:
        examples = examples[: args.limit]
    print(
        f"Loaded {len(examples)} examples "
        f"({sum(1 for example in examples if example.canaries)} with canaries)",
        flush=True,
    )

    systems = build_systems(config, dry_run=args.dry_run)
    results: dict[str, list[dict[str, Any]]] = {name: [] for name in args.systems}

    for system_name in args.systems:
        system = systems[system_name]
        print(f"\n=== Running {system_name} ===", flush=True)
        for i, ex in enumerate(examples, 1):
            try:
                out = system.run(ex)
                row = {
                    "example_id": ex.id,
                    "answer": out.answer,
                    "gold": ex.gold_answer,
                    "gold_answers": ex.gold_answers or ([ex.gold_answer] if ex.gold_answer else []),
                    "answer_types": ex.gold_answer_types,
                    "document_id": ex.document_id,
                    "unanswerable": ex.unanswerable,
                    "f1": multi_gold_token_f1(
                        out.answer,
                        ex.gold_answers or ([ex.gold_answer] if ex.gold_answer else []),
                    ),
                    "em": multi_gold_exact_match(
                        out.answer,
                        ex.gold_answers or ([ex.gold_answer] if ex.gold_answer else []),
                    ),
                    "cloud_tokens": out.cloud_tokens,
                    "cloud_input_tokens": out.cloud_input_tokens,
                    "cloud_output_tokens": out.cloud_output_tokens,
                    "cloud_cached_input_tokens": out.cloud_cached_input_tokens,
                    "local_tokens": out.local_tokens,
                    "local_input_tokens": out.local_input_tokens,
                    "local_output_tokens": out.local_output_tokens,
                    "cloud_cost_usd": out.cloud_cost_usd,
                    "local_cost_usd": out.local_cost_usd,
                    "cost_usd": out.cost_usd,
                    "latency_ms": out.latency_ms,
                    "boundary_bytes": out.boundary_bytes,
                    "source_bytes": out.source_bytes,
                    "exposure_by_stage": out.exposure_by_stage,
                    "canaries_exposed": out.canaries_exposed,
                    "canaries_leaked": out.canaries_leaked,
                    "canary_exposure": canary_leakage_rate(out.canaries_exposed, ex.canaries),
                    # Backward-compatible alias for existing result consumers.
                    "canary_leakage": canary_leakage_rate(out.canaries_exposed, ex.canaries),
                    "retries": out.retries,
                    "escalations": out.escalations,
                    "error": out.error,
                }
                results[system_name].append(row)
                print(
                    f"  [{i}/{len(examples)}] {ex.id[:20]}... "
                    f"F1={row['f1']:.3f} cloud_tok={row['cloud_tokens']} local_tok={row['local_tokens']}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - one failed task must not abort a study.
                results[system_name].append(
                    {"example_id": ex.id, "error": str(exc), "f1": 0.0, "em": 0.0}
                )
                print(f"  [{i}/{len(examples)}] ERROR {ex.id}: {exc}", flush=True)

    # Aggregate
    summary: dict[str, dict[str, Any]] = {}
    for name, rows in results.items():
        valid = [r for r in rows if not r.get("error")]
        by_answer_type: dict[str, dict[str, Any]] = {}
        for row in valid:
            answer_types = cast(list[str], row.get("answer_types") or ["unknown"])
            answer_type = "unanswerable" if row.get("unanswerable") else answer_types[0]
            bucket = by_answer_type.setdefault(
                answer_type, {"n": 0, "f1_sum": 0.0, "em_sum": 0.0}
            )
            bucket["n"] += 1
            bucket["f1_sum"] += row["f1"]
            bucket["em_sum"] += row["em"]
        for bucket in by_answer_type.values():
            bucket["mean_f1"] = bucket.pop("f1_sum") / bucket["n"]
            bucket["mean_em"] = bucket.pop("em_sum") / bucket["n"]
        summary[name] = {
            "n": len(rows),
            "mean_f1": sum(r["f1"] for r in valid) / max(len(valid), 1),
            "mean_em": sum(r["em"] for r in valid) / max(len(valid), 1),
            "total_cloud_tokens": sum(r.get("cloud_tokens", 0) for r in valid),
            "total_cloud_input_tokens": sum(r.get("cloud_input_tokens", 0) for r in valid),
            "total_cloud_output_tokens": sum(r.get("cloud_output_tokens", 0) for r in valid),
            "total_cloud_cached_input_tokens": sum(
                r.get("cloud_cached_input_tokens", 0) for r in valid
            ),
            "total_local_input_tokens": sum(r.get("local_input_tokens", 0) for r in valid),
            "total_local_output_tokens": sum(r.get("local_output_tokens", 0) for r in valid),
            "total_cloud_cost_usd": sum(r.get("cloud_cost_usd", 0) for r in valid),
            "total_local_cost_usd": sum(r.get("local_cost_usd", 0) for r in valid),
            "total_cost_usd": sum(r.get("cost_usd", 0) for r in valid),
            "mean_boundary_bytes": sum(r.get("boundary_bytes", 0) for r in valid) / max(len(valid), 1),
            "mean_source_bytes": sum(r.get("source_bytes", 0) for r in valid) / max(len(valid), 1),
            "canary_exposure_rate": sum(r.get("canary_exposure", 0) for r in valid) / max(len(valid), 1),
            "canary_leakage_rate": sum(r.get("canary_leakage", 0) for r in valid) / max(len(valid), 1),
            "total_retries": sum(r.get("retries", 0) for r in valid),
            "by_answer_type": by_answer_type,
        }
        print(
            f"\n{name}: F1={summary[name]['mean_f1']:.3f} "
            f"cloud_tokens={summary[name]['total_cloud_tokens']}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump({"summary": summary, "per_example": results}, f, indent=2)
    print(f"\nWrote {output_path}")

    # Cost projection for full run
    full_n = data_cfg.full_size or 150
    pilot_n = len(examples)
    if pilot_n > 0:
        print(f"\n--- Full run projection (N={full_n}) ---")
        for name, s in summary.items():
            projected_cost = s["total_cost_usd"] / pilot_n * full_n
            print(f"  {name}: ~${projected_cost:.2f} cloud API cost")


if __name__ == "__main__":
    main()
