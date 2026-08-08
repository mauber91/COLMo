# Phase 2 paired pilot report

> Data source: **deterministic-cloud + real-local qwen36-ultimate smoke data**.
> This is a connectivity and harness smoke result, not a model-quality claim or a final QASPER result.

## Results

| System | N | Failures | F1 | EM | Quality retention | Cloud-token reduction | Total cost | Cost reduction | Delegation share | Citation validity | Evidence validity | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud-only | 5 | 0 | 1.000 | 1.000 | 100.0% | 0.0% | $0.001575 | 0.0% | 0.0% | 100.0% | 100.0% | $0.000315 |
| local-only | 5 | 0 | 0.481 | 0.200 | 48.1% | 100.0% | $0.004131 | -162.3% | 0.0% | 100.0% | 100.0% | $0.004131 |
| static-colmo | 5 | 0 | 0.481 | 0.200 | 48.1% | -78.1% | $0.007847 | -398.2% | 100.0% | 100.0% | 100.0% | $0.007847 |

## Interpretation guardrails

- Static COLMo delegated 100.0% of recorded subtasks.
- Against this deterministic control, static COLMo increased cloud tokens by 78.1% and increased total configured cost by 398.2%; this is an observed paired result, not a general savings claim.
- Static COLMo is dominated on measured quality, cost, cloud tokens, and latency by another system.
- Validity rates are deterministic source-link checks; they are not semantic entailment judgments.
- Advance beyond smoke testing only after frozen, paired validation tasks and failure audits are recorded.

## Paired uncertainty

Percentile 95% intervals from 10,000 seeded resamples of 5 document clusters. Deltas are static COLMo minus cloud-only; failures remain in the sample.

| Estimand | Estimate [95% CI] | Favorable direction |
|---|---:|---|
| F1 delta | -0.519 [-0.740, -0.246] | Higher |
| Quality retention | 48.07% [26.00%, 75.41%] | Higher |
| Cost delta (USD/task) | 0.001254 [0.001089, 0.001442] | Lower |
| Cloud-token delta (tokens/task) | 57.2 [46.2, 67.6] | Lower |
| Model-latency delta (ms/task) | 2418.6 [2130.6, 2756.6] | Lower |

## Local-compute price sensitivity

Measured local inference time is repriced; cloud token charges are held fixed.

| Local GPU-hour rate | Cloud-only cost | Static COLMo cost | Cost reduction |
|---:|---:|---:|---:|
| $0.00 | $0.001575 | $0.002860 | -81.6% |
| $0.25 | $0.001575 | $0.003691 | -134.4% |
| $0.75 | $0.001575 | $0.005353 | -239.9% |
| $1.50 | $0.001575 | $0.007847 | -398.2% |
| $3.00 | $0.001575 | $0.012833 | -714.8% |

Static COLMo break-even rate: **$-0.39/GPU-hour, so no nonnegative local-compute price breaks even under this cloud-token pattern**.

## Runtime identity

- Requested local alias: `qwen36-ultimate`
- Served model identity: `aeon`
- Fixture SHA-256: `943354c22fd3aa6651a45e880d5cec995c4595c28bb0954a7eadadfa345796d9`
- Config SHA-256: `53a527d76535c0c966ab14571d6fd038e49552766f0bd0ee17777162ba31ee9e`
- Prompt version: `phase2-v1`
- Router version: `static-v1`
