# Phase 2 paired pilot report

> Data source: **deterministic-cloud + real GX10 qwen36-ultimate smoke data**.
> This is a connectivity and harness smoke result, not a model-quality claim or a final QASPER result.

## Results

| System | N | F1 | EM | Quality retention | Cloud-token reduction | Total cost | Cost reduction | Delegation share | Citation validity | Evidence validity | Cost/success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud-only | 5 | 1.000 | 1.000 | 100.0% | 0.0% | $0.001575 | 0.0% | 0.0% | 100.0% | 100.0% | $0.000315 |
| local-only | 5 | 0.481 | 0.200 | 48.1% | 100.0% | $0.003971 | -152.1% | 0.0% | 100.0% | 100.0% | $0.003971 |
| static-colmo | 5 | 0.478 | 0.200 | 47.8% | -78.7% | $0.008012 | -408.7% | 100.0% | 100.0% | 100.0% | $0.008012 |

## Interpretation guardrails

- Static COLMo delegated 100.0% of recorded subtasks.
- Against this deterministic control, static COLMo increased cloud tokens by 78.7% and increased total configured cost by 408.7%; this is an observed smoke result, not a savings claim.
- Validity rates are deterministic source-link checks; they are not semantic entailment judgments.
- Advance beyond smoke testing only after frozen, paired validation tasks and failure audits are recorded.

## Runtime identity

- Requested local alias: `qwen36-ultimate`
- Served model identity: `aeon`
- Fixture SHA-256: `943354c22fd3aa6651a45e880d5cec995c4595c28bb0954a7eadadfa345796d9`
- Config SHA-256: `5c3580f6752ac86514362c05ba2bd273b3510bbf139a50f0a3717c269765afa0`
