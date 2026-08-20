# COLMo context

> Last updated: 2026-08-19
> Purpose: one-read project state for engineers and coding agents

## Thesis

COLMo (Cloud Orchestrated Local Models) tests whether a strong cloud supervisor
can reduce total LLM inference cost by assigning token-heavy reading to locally
hosted workers without losing too much quality.

The goal is economics, not privacy. The primary outcomes are quality,
configured total cost, cloud communication, latency, and operational failures.

```text
net savings = avoided cloud reading cost
              - cloud supervision cost
              - local runtime cost
              - retry/escalation/failure cost
```

## Current scientific answer

The static policy is a no-go for frozen-test evaluation. On a seeded QASPER
development diagnostic with 20 questions from 20 distinct papers:

| System | F1 | Cost scenario | Cloud units | Mean latency | Failures |
|---|---:|---:|---:|---:|---:|
| deterministic gold ceiling | 1.000 | $0.201840 | 77,904 | 0.025 s | 0 |
| Qwen-based local-only | 0.324 | $0.095229 | 0 | 11.428 s | 0 |
| static COLMo | 0.293 | $0.123361 | 3,684 | 12.732 s | 1 |

Static COLMo retained 29.3% F1 (document-clustered 95% interval:
16.0–44.1%) and is dominated by local-only on quality, cost, cloud units, and
latency. At $1.50/GPU-hour it is 38.9% cheaper than the gold ceiling, with a
$2.61/GPU-hour break-even rate, but the ceiling is deterministic rather than a
live model. Cloud units are whitespace-token estimates, not billing tokens.

The primary artifact is
`experiments/phase2-qasper-qwen-diagnostic-v1/`; the report is
`reports/phase2_qasper_qwen_diagnostic_v1.md`.

## Architecture

```text
Task
  → cloud planner (question + document metadata; no source text)
  → normalized static routes
  → local extraction over token-attributed chunks
  → deterministic document/chunk/evidence citation checks
  → cloud synthesis from validated findings and locators
  → final locator check
  → paired failure-inclusive evaluation, checkpoints, and manifest
```

Core contracts:

- `colmo.schemas.Task`: normalized question, documents, grading labels, evidence.
- `colmo.harness.adapters.base.ModelClient`: async provider-neutral model seam.
- `colmo.harness.model_execution.ModelExecution`: validated cloud-supervisor and
  local-worker assembly from provider and pricing configuration.
- `colmo.systems.static_colmo.StaticCOLMoSystem`: implemented Phase 2 policy.
- `colmo.schemas.TraceEvent` / `RunRecord`: task-attributed execution records.
- `colmo.phase2.Phase2Checkpoint`: resumable system/task cell with provenance.
- `colmo.reproducibility.RunManifest`: source and immutable-input identity.
- `colmo.statistics`: paired document-cluster bootstrap and cost repricing.

Phase 2 prompts are packaged under `colmo/prompts/phase2-v1/` and hashed as a
bundle. A prompt edit requires a new version.

## Delivered controls

- Strict Pydantic task/config/pricing/trace/checkpoint contracts.
- Official QASPER normalization preserving multiple annotations, answer kinds,
  evidence, and unanswerable semantics.
- Document-disjoint 84/30/36 development/validation/frozen-test manifest.
- Deterministic, document-diverse 20-paper development selection with hashes.
- Cloud-only, local-only, and static-COLMo paired execution paths.
- Real Qwen-based and LFM2.5 OpenAI-compatible endpoint runs.
- Configuration-driven deterministic or live-cloud model assembly; no live-cloud
  result is claimed.
- Exact citation/location gates and request-boundary hashes/byte counts.
- Failure-inclusive aggregation with stable failure taxonomy.
- Seeded 10,000-sample document-cluster intervals.
- Local GPU-hour sensitivity, break-even analysis, and Pareto dominance.
- Per-cell checkpoints and resume guarded by config, data, pricing, split,
  lock, prompt, installed-package, and source identities.
- Config/data/split/pricing/lock/prompt/source run manifests.
- Ruff, strict mypy, pytest, deterministic E2E, and package-build CI gates.
- Evidence-matched five-page technical report.

## Not delivered; do not imply

- A live cloud-supervisor QASPER baseline.
- Evidence of deployment savings or live-cloud quality retention.
- A semantic verifier, retry/escalation policy, or paired verifier ablation.
- Immutable public local weight revision, quantization, power mode, or measured
  electricity/amortization cost.
- Blinded semantic/citation labels or repeatability trials.
- A second long-document dataset or frozen-test result.
- A privacy guarantee.

## Commands

```bash
make sync
make check
make build

# Offline deterministic evidence
uv run colmo doctor
uv run colmo phase1-demo

# QASPER development diagnostic
make qasper-pilot
uv run colmo doctor \
  --config configs/experiments/phase2-qasper-qwen-diagnostic.yaml \
  --online
make phase2-qasper
make phase2-qasper-resume
```

## Local endpoints

| Endpoint | Requested alias | Reported completion identity |
|---|---|---|
| `http://100.82.97.34:8000/v1` | `qwen36-ultimate` | `aeon` |
| `http://100.82.97.34:8001/v1` | `lfm2.5-2.6b` | endpoint alias |

These addresses are user-network-specific, not reproduction URLs. The Qwen
diagnostic records `vllm-0.24.0+aeon.sm121a.dflash`, a declared 229,376-token
context limit, and NVIDIA DGX Spark hardware; public revision, quantization, and
power mode remain unknown.

## Research controls

- Preserve `docs/PRE_REGISTRATION.md`; corrections require a dated amendment.
- Never tune on or open the frozen QASPER test membership.
- Match tasks, labels, decoding, failure policy, and pricing functions.
- Include failures in primary aggregates with incurred cost and latency.
- Keep reference answers and evidence outside all inference requests.
- Do not equate fewer cloud units with lower total cost.
- Do not call exact citation resolution semantic entailment.
- Do not describe deterministic controls as live model results.
- New verifier conditions must replay frozen initial local outputs.

## Best next experiment

Freeze the 20 local outputs, run an actual cloud-only baseline, and implement a
typed verifier/retry/escalation replay over those same outputs. Label every
natural local error and verifier decision. Advance only if a cloud intervention
makes the delegated system nondominated on at least one meaningful
quality–cost–latency axis. Do not touch the test split before that gate.
