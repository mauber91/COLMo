# Phase 1 deterministic baseline comparison

> This is a harness-validation experiment using scripted mock models, not evidence about model quality.

## Protocol

- Paired tasks: 5
- Systems: cloud-only and local-only
- Success rule: normalized exact match
- Token counts: deterministic whitespace-token proxy reported by the mock adapters
- Cloud cost: configured token price; local cost: configured GPU-runtime scenario
- Fixture SHA-256: `943354c22fd3aa6651a45e880d5cec995c4595c28bb0954a7eadadfa345796d9`
- Config SHA-256: `b2c39ca922733a40d662256926ff66ca522ce08c4d55f34cbc2191d0411c8e09`
- Pricing: `phase1-mock-v1` (`72d562fdb82d56b342218f06cbb1730679c522a11a714a988860c0de98b03d72`)
- Reproduce: `uv run colmo phase1-demo`

## Results

| System | N | F1 | EM | Cloud in/cached/out | Local in/out | Cloud cost | Local cost | Total cost | Cost/success | Nominal latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cloud-only | 5 | 1.000 | 1.000 | 263/0/15 | 0/0 | $0.000808 | $0.000000 | $0.000808 | $0.000162 | 600.0 ms |
| local-only | 5 | 0.700 | 0.600 | 0/0/0 | 263/11 | $0.000000 | $0.000167 | $0.000167 | $0.000056 | 400.0 ms |

## Paired comparison

- Local quality retention: 70.0%
- Local total-cost reduction: 79.4%
- Local cloud-token reduction: 100.0%

The scripted local model intentionally misses two tasks, so the report exercises quality-loss and cost-per-success calculations. These numbers must not be cited as QASPER or live-model results.

## Limitations

Mock tokenization, latency, and responses are synthetic. The experiment validates orchestration, accounting, grading, and report generation only. Live conclusions require the versioned QASPER split, real model endpoints, repeated trials, and uncertainty estimates described in the evaluation protocol.
