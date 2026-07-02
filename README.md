# COLMo

**Cloud-Offloaded Local Model Orchestration** — empirical study of verifier-gated delegation from a frontier cloud supervisor to locally hosted workers.

## Overview

COLMo measures whether an independent verification loop (schema → evidence → spot-check → retry/escalate) lets a cloud frontier model offload work to local models without sacrificing quality, and whether local workers reduce privacy exposure compared to cloud mini-models.

**Local deployment:** NVIDIA DGX Spark running **Qwen3-27B** or **Qwen3-35B-A3B** via vLLM/Ollama.

**Positioned against:** [MinionS](https://proceedings.mlr.press/v267/narayan25a.html) (ICML 2025), [PAPILLON](https://aclanthology.org/2025.naacl-long.173/) (NAACL 2025).

## Quick start

```bash
# Install
pip install -e ".[dev]"

# Configure (copy and edit)
cp configs/default.yaml configs/local.yaml
# Set cloud API key, DGX Spark endpoint, model names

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
