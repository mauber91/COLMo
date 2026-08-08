# Phase 2 paired pilot report

> Data source: **deterministic-cloud + real-local lfm2.5-2.6b smoke data**.
> This is a connectivity and harness smoke result, not a model-quality claim or a final QASPER result.

## Results

| System | N | Failures | F1 | EM | Quality retention | Cloud-token reduction | Total cost | Cost reduction | Delegation share | Citation validity | Evidence validity | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud-only | 5 | 0 | 1.000 | 1.000 | 100.0% | 0.0% | $0.001575 | 0.0% | 0.0% | 100.0% | 100.0% | $0.000315 |
| local-only | 5 | 0 | 0.604 | 0.400 | 60.4% | 100.0% | $0.024373 | -1447.5% | 0.0% | 100.0% | 100.0% | $0.012187 |
| static-colmo | 5 | 0 | 0.530 | 0.200 | 53.0% | -67.8% | $0.045686 | -2800.7% | 100.0% | 100.0% | 100.0% | $0.045686 |

## Interpretation guardrails

- Static COLMo delegated 100.0% of recorded subtasks.
- Against this deterministic control, static COLMo increased cloud tokens by 67.8% and increased total configured cost by 2800.7%; this is an observed paired result, not a general savings claim.
- Static COLMo is dominated on measured quality, cost, cloud tokens, and latency by another system.
- Validity rates are deterministic source-link checks; they are not semantic entailment judgments.
- Advance beyond smoke testing only after frozen, paired validation tasks and failure audits are recorded.

## Paired uncertainty

Percentile 95% intervals from 10,000 seeded resamples of 5 document clusters. Deltas are static COLMo minus cloud-only; failures remain in the sample.

| Estimand | Estimate [95% CI] | Favorable direction |
|---|---:|---|
| F1 delta | -0.470 [-0.651, -0.232] | Higher |
| Quality retention | 52.99% [34.86%, 76.83%] | Higher |
| Cost delta (USD/task) | 0.008822 [0.007183, 0.010318] | Lower |
| Cloud-token delta (tokens/task) | 49.6 [43.6, 55.6] | Lower |
| Model-latency delta (ms/task) | 20695.3 [16840.1, 24284.3] | Lower |

## Local-compute price sensitivity

Measured local inference time is repriced; cloud token charges are held fixed.

| Local GPU-hour rate | Cloud-only cost | Static COLMo cost | Cost reduction |
|---:|---:|---:|---:|
| $0.00 | $0.001575 | $0.002622 | -66.5% |
| $0.25 | $0.001575 | $0.009800 | -522.2% |
| $0.75 | $0.001575 | $0.024154 | -1433.6% |
| $1.50 | $0.001575 | $0.045686 | -2800.7% |
| $3.00 | $0.001575 | $0.088749 | -5534.8% |

Static COLMo break-even rate: **$-0.04/GPU-hour, so no nonnegative local-compute price breaks even under this cloud-token pattern**.

## Runtime identity

- Requested local alias: `lfm2.5-2.6b`
- Served model identity: `lfm2.5-2.6b`
- Fixture SHA-256: `943354c22fd3aa6651a45e880d5cec995c4595c28bb0954a7eadadfa345796d9`
- Config SHA-256: `5dc86296ccbf1840ef3f1e2f7208a703c01caf287a2757e81b77489d70fb24e7`
- Prompt version: `phase2-v1`
- Router version: `static-v1`
