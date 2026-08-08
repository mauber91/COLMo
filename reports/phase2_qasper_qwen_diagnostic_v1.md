# QASPER development diagnostic

> Data source: **QASPER qasper-dev-v0.3; deterministic cloud ceiling + real local qwen36-ultimate**.
> This exploratory development diagnostic measures the local worker and static orchestration path against a gold-backed deterministic cloud ceiling. It is not a live-cloud comparison or a hypothesis test.

## Results

| System | N | Failures | F1 | EM | Quality retention | Cloud-token reduction | Total cost | Cost reduction | Delegation share | Citation validity | Evidence validity | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud-only | 20 | 0 | 1.000 | 1.000 | 100.0% | 0.0% | $0.201840 | 0.0% | 0.0% | 100.0% | 95.0% | $0.010092 |
| local-only | 20 | 0 | 0.324 | 0.100 | 32.4% | 100.0% | $0.095229 | 52.8% | 0.0% | 100.0% | 90.0% | $0.047615 |
| static-colmo | 20 | 1 | 0.293 | 0.100 | 29.3% | 95.3% | $0.123361 | 38.9% | 100.0% | 86.8% | 95.0% | $0.061680 |

## Interpretation guardrails

- Static COLMo delegated 100.0% of recorded subtasks.
- Against this deterministic control, static COLMo reduced cloud tokens by 95.3% and reduced total configured cost by 38.9%; this is an observed paired result, not a general savings claim.
- Static COLMo is dominated on measured quality, cost, cloud tokens, and latency by another system.
- Validity rates are deterministic source-link checks; they are not semantic entailment judgments.
- Do not promote these numbers to a main result until the frozen live-cloud matrix, second domain, and manual failure audit are complete.

## Paired uncertainty

Percentile 95% intervals from 10,000 seeded resamples of 20 document clusters. Deltas are static COLMo minus cloud-only; failures remain in the sample.

| Estimand | Estimate [95% CI] | Favorable direction |
|---|---:|---|
| F1 delta | -0.707 [-0.840, -0.559] | Higher |
| Quality retention | 29.32% [15.96%, 44.11%] | Higher |
| Cost delta (USD/task) | -0.003924 [-0.005341, -0.002580] | Lower |
| Cloud-token delta (tokens/task) | -3711.0 [-4399.8, -3061.6] | Lower |
| Model-latency delta (ms/task) | 12706.6 [10804.2, 14727.3] | Lower |

## Failure audit

- `static-colmo:citation_validation`: 1

## Local-compute price sensitivity

Measured local inference time is repriced; cloud token charges are held fixed.

| Local GPU-hour rate | Cloud-only cost | Static COLMo cost | Cost reduction |
|---:|---:|---:|---:|
| $0.00 | $0.201840 | $0.017670 | 91.2% |
| $0.25 | $0.201840 | $0.035285 | 82.5% |
| $0.75 | $0.201840 | $0.070515 | 65.1% |
| $1.50 | $0.201840 | $0.123361 | 38.9% |
| $3.00 | $0.201840 | $0.229051 | -13.5% |

Static COLMo break-even rate: **$2.61/GPU-hour**.

## Runtime identity

- Requested local alias: `qwen36-ultimate`
- Served model identity: `aeon`
- Fixture SHA-256: `2aabb28b8e23646ffd45544495c5e57f176bc7c7d18dc1a82173803e4da42af4`
- Config SHA-256: `4916c138f57327866714655dd387780e321b4045a009d7921495dde1b3ba416d`
- Prompt version: `phase2-v1`
- Router version: `static-v1`
