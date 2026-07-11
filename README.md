# COLMo

**Cloud Orchestrated Local Models** — save cloud API spend by splitting work: the frontier model plans and supervises; local models do the token-heavy reading.

## Overview

COLMo is a **cost-arbitrage architecture**. Cloud models are strong at planning and judgment but expensive per token. Local models on your own hardware are weaker but cheap at marginal cost — and they can hold private documents without sending them to an API.

The split:

| Tier | Role | Token volume |
|------|------|--------------|
| **Cloud supervisor** | Decompose tasks, route subtasks, verify outputs, synthesize the final answer | Low |
| **Local workers** | Read document chunks, extract spans, summarize, compare — the heavy lifting | High |

The cloud model never ingests the full private corpus — only subtask specs and filtered worker outputs. That is where the savings come from: **most tokens stay local; the API bill stays small.**

This repo empirically tests whether that split works:

1. **Cost** — does COLMo cut cloud tokens by ≥3× vs cloud-only on long-document QA?
2. **Quality** — does it retain ≥95% of cloud-only answer quality?
3. **Safety** — does a cloud verification loop (schema → evidence → spot-check → retry) make offloading reliable, or does quality collapse?
4. **Privacy** — when cheap cloud mini-workers match on cost–quality, do local workers leak less private data (canary-measured)?

**Local deployment:** NVIDIA DGX Spark serving **qwen36-ultimate** (vLLM, OpenAI-compatible API) over Tailscale.

**Positioned against:** [MinionS](https://proceedings.mlr.press/v267/narayan25a.html) (ICML 2025), [PAPILLON](https://aclanthology.org/2025.naacl-long.173/) (NAACL 2025).

## Quick start

```bash
# Install
pip install -e ".[dev]"

# Configure (copy example, then set cloud API key)
cp configs/local.yaml.example configs/local.yaml
export OPENAI_API_KEY=sk-...
export LOCAL_API_KEY=EMPTY   # vLLM on Spark often accepts any bearer token

# Download QASPER Domain B subset (150 examples, frozen with seed=42)
python scripts/download_qasper.py

# Verify Spark endpoint (Tailscale must be connected)
curl http://100.82.97.34:8000/v1/models

# Run 20-example pilot (dry-run mode works without API keys)
python scripts/run_pilot.py --config configs/local.yaml --dry-run

# Run with live models
python scripts/run_pilot.py --config configs/local.yaml
```

## Repository layout

```
colmo/                  # Python package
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
- [Initial context](research/initial-fable.md) — DGX Spark deployment notes

## Systems implemented

| System | Module |
|--------|--------|
| COLMo v0 | `colmo.systems.colmo_v0` |
| Cloud-only | `colmo.systems.baselines.cloud_only` |
| Local-only | `colmo.systems.baselines.local_only` |
| Naive preprocess | `colmo.systems.baselines.naive_preprocess` |
| Cloud-mini-workers | `colmo.systems.baselines.cloud_mini_workers` |
| MinionS-style | `colmo.systems.baselines.minions_style` |
| No-verifier ablation | `colmo.systems.baselines.colmo_no_verifier` |

## License

TBD
