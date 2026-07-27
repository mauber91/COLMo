# COLMo

**Cloud Orchestrated Local Models** — an experimental harness for testing whether a frontier cloud supervisor can delegate token-heavy document work to local models at a better quality–cost trade-off.

## Overview

COLMo tests a systems hypothesis: cloud models may be best used for planning, verification, escalation, and synthesis, while local models perform high-volume reading, extraction, and compression. The primary outcome is quality, cloud-token use, total cost, and latency—not privacy.

The split:

| Tier | Role | Token volume |
|------|------|--------------|
| **Cloud supervisor** | Decompose tasks, route subtasks, verify outputs, synthesize the final answer | Low |
| **Local workers** | Read document chunks, extract spans, summarize, compare — the heavy lifting | High |

Under a selected delegation policy, the supervisor receives structured worker outputs and only the source material required for verification or escalation. Cloud-only and full-document escalation deliberately send more context. Local inference is not free: all reported comparisons must include a stated local-cost assumption.

This repo empirically tests whether that split works:

1. **Quality and cost** — can delegation reduce cloud tokens and total cost without materially reducing answer quality?
2. **Verification** — does verification and selective escalation justify their added cost and latency?
3. **Routing** — when is local execution appropriate and when should the supervisor escalate?

Cloud exposure is a secondary measurement. Canary probes record literal canaries present in cloud-bound requests; they are not a general privacy guarantee.

**Local deployment:** NVIDIA DGX Spark serving **qwen36-ultimate** (vLLM, OpenAI-compatible API) over Tailscale.

**Positioned against:** [MinionS](https://proceedings.mlr.press/v267/narayan25a.html) (ICML 2025), [PAPILLON](https://aclanthology.org/2025.naacl-long.173/) (NAACL 2025).

## Quick start

```bash
# COLMo requires Python 3.12+.
# Install uv: https://docs.astral.sh/uv/
uv venv --python 3.12
uv sync --extra dev

# Run the fixed five-task, no-API baseline experiment.
uv run colmo phase1-demo

# Run static delegation against the configured GX10 local endpoint.
# The smoke uses a deterministic cloud control until a live cloud model is configured.
uv run colmo phase2-smoke

# Configure (copy example, then set cloud API key)
cp configs/local.yaml.example configs/local.yaml
export OPENAI_API_KEY=sk-...
export LOCAL_API_KEY=EMPTY   # vLLM on Spark often accepts any bearer token

# Download the deterministic seed=42 working subset. Record its SHA-256 and IDs
# before treating any evaluation split as frozen.
uv run python scripts/download_qasper.py

# Set `local.base_url` in configs/local.yaml for your own local server, then verify it.
curl http://YOUR_LOCAL_HOST:8000/v1/models

# Run 20-example pilot (dry-run mode works without API keys)
uv run python scripts/run_pilot.py --config configs/local.yaml --dry-run

# Run with live models
uv run python scripts/run_pilot.py --config configs/local.yaml
```

## Repository layout

```
colmo/                  # Python package
  schemas.py            # Typed task, trace, delegation, and run contracts
  config.py             # Validated experiment configuration
  pricing.py            # Versioned token and GPU-runtime cost models
  phase1.py             # Reproducible five-task baseline experiment
  phase2.py             # Real-GX10 static-delegation smoke experiment
  harness/              # LLM adapters, accounting, cache, prompts
  systems/              # COLMo v0 + baselines
  data/                 # Dataset loaders, canary injection
  metrics/              # Quality, cost, privacy metrics
configs/                # Frozen experiment configs
docs/                   # Research plan, related work, pre-registration
prompts/v1/             # Versioned prompt templates
scripts/                # Pilot and full-run entry points
research/               # Project context notes
```

## Documentation

- [CONTEXT.md](CONTEXT.md) — **start here for LLM agents** (project state, done, next)
- [Research plan](docs/RESEARCH_PLAN.md) — full 17-section plan
- [Related work](docs/RELATED_WORK.md) — one-sentence-delta table
- [Pre-registration](docs/PRE_REGISTRATION.md) — frozen hypotheses
- [Pre-registration amendments](docs/PRE_REGISTRATION_AMENDMENTS.md) — dated corrections
- [Evaluation protocol](docs/evaluation_protocol.md) — Phase 1 scope, controls, and analysis rules
- [Metric definitions](docs/metrics.md) — formulas and aggregation rules
- [Cost model](docs/cost_model.md) — pricing assumptions and sensitivity analysis
- [Phase 1 decision record](docs/adr/0001-phase-one-boundaries.md) — deliberately deferred work
- [Implementation plan](docs/implementation_plan.md) — delivered scope and prioritized next steps
- [Deterministic comparison](reports/phase1_baseline_comparison.md) — five-task harness validation
- [Initial context](research/initial-fable.md) — DGX Spark deployment notes

## Systems implemented

| System | Module |
|--------|--------|
| COLMo v0 | `colmo.systems.colmo_v0` |
| Cloud-only | `colmo.systems.baselines.cloud_only` |
| Local-only | `colmo.systems.baselines.cloud_only.LocalOnlySystem` |
| Typed cloud/local baselines | `colmo.systems.typed_baselines` |
| Static COLMo | `colmo.systems.static_colmo` |
| Naive preprocess | `colmo.systems.baselines.naive_preprocess` |
| Cloud-mini-workers | `colmo.systems.baselines.cloud_mini_workers` |
| MinionS-style | `colmo.systems.baselines.minions_style` |
| No-verifier ablation | `colmo.systems.baselines.minions_style.ColmoNoVerifierSystem` |

## Current Phase 2 status

Phase 2 is active. The repository now includes a document-disjoint QASPER split manifest, normalized async baselines, static cloud/local delegation, chunk-attributed local findings, deterministic citation validation, cloud-boundary request fingerprints, and a real GX10 smoke command. The requested local alias is `qwen36-ultimate`; the endpoint currently reports the served identity as `aeon`, which is retained as a reproducibility caveat.

| Artifact | Tasks | Systems | Purpose |
|---|---:|---|---|
| Phase 1 deterministic comparison | 5 paired fixtures | Cloud-only, local-only | Validate orchestration, accounting, grading, traces, and report generation |
| Historical live local-only pilot | 20 QASPER tasks | Local-only | Early observation only; not a matched COLMo comparison |
| Phase 2 GX10 smoke | 5 paired fixtures | Cloud control, local-only, static COLMo | Real local endpoint integration and contract validation; deterministic cloud |

The smoke completed without protocol, parsing, or citation failures and confirmed that static cloud calls received zero complete source-document bytes. It does not establish quality parity or savings: the cloud supervisor is deterministic, the fixture has only five tasks, and static orchestration increased cloud tokens and configured cost in this run. See [the smoke report](reports/phase2_gx10_smoke.md) and [the implementation plan](docs/implementation_plan.md) for the Phase 2 exit gates.

## Known limitations

- The QASPER split memberships are frozen, but the Phase 2 development pilot has not yet run on them.
- Local GPU-runtime cost is explicit; measured electricity, hardware amortization, retrieval, and reranking inputs still need live sensitivity scenarios.
- The GX10 smoke uses a deterministic cloud supervisor because no live cloud API key is configured; its quality ceiling, cloud cost, and cloud latency are controls rather than model observations.
- The five-task output is an intermediate artifact, not a statistical evaluation or failure-analysis report.
- Verification, routing, and ablation results remain experimental; do not infer quality parity or savings from mock runs.

## License

TBD
