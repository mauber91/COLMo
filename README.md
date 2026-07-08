# COLMo

**Cloud Orchestrated Local Models** — empirical study of verifier-gated delegation from a frontier cloud supervisor to locally hosted workers.

## Overview

COLMo measures whether an independent verification loop (schema → evidence → spot-check → retry/escalate) lets a cloud frontier model offload work to local models without sacrificing quality, and whether local workers reduce privacy exposure compared to cloud mini-models.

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

- [Research plan](docs/RESEARCH_PLAN.md) — full 17-section plan
- [Related work](docs/RELATED_WORK.md) — one-sentence-delta table
- [Pre-registration](docs/PRE_REGISTRATION.md) — frozen hypotheses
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
