# Pre-Registration — COLMo Empirical Study

**Frozen:** 2026-07-02  
**Status:** Pre-pilot (update commit hash after prompt freeze)  
**Literature review:** [`RELATED_WORK.md`](RELATED_WORK.md) (MinionS, PAPILLON, edge-SLM/cloud-LLM surveys)  
**Full plan:** [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md)

## Primary hypotheses

### H1 — Quality retention
COLMo v0 achieves **≥95%** of cloud-only F1 (Domain B doc-QA) on the full N=150 evaluation split.

- **Primary metric:** token-level F1 (normalized answer)
- **Falsification:** COLMo F1 < 90% of cloud-only F1
- **Secondary:** exact match rate

### H2 — Cloud cost reduction
COLMo v0 reduces cloud token usage by **≥3×** compared to cloud-only on Domain B.

- **Primary metric:** total cloud input + output tokens per example
- **Falsification:** reduction < 2×
- **Note:** with 27B local workers, expect smaller savings than MinionS's 5.7× — pre-registering 3× as conservative threshold

### H3 — Verifier is load-bearing
Removing the verification loop (`colmo-no-verifier`) drops F1 by **≥5 percentage points** OR produces equal F1 with ≥2× more cloud tokens (retry waste without verifier).

- **Falsification:** quality within 2 pp of full COLMo v0

### H4 — Privacy advantage of local workers
At matched quality (±3 pp F1), local workers leak **strictly fewer** injected canaries to the cloud than the cloud-mini-workers baseline.

- **Primary metric:** canary leakage rate = (# canaries found in cloud-bound messages) / (# injected)
- **Falsification:** leakage difference < 2 pp between local and cloud-mini

### H5 — Evidence verification catch-rate
Evidence-consistency checks catch **≥60%** of hand-labeled bad delegations (N≈150 labeled in Week 4).

- **Falsification:** catch-rate < 40%

## Experimental constants (frozen before pilot)

| Parameter | Value |
|-----------|-------|
| Cloud supervisor | `gpt-4o` (or `claude-sonnet-4` — pick one, hold fixed) |
| Local worker (primary) | `Qwen3-27B-Instruct` on DGX Spark |
| Local worker (ablation) | `Qwen3-35B-A3B` MoE |
| Cloud-mini control | `gpt-4o-mini` |
| Domain B pilot size | N=20 |
| Domain B full size | N=150 |
| Temperature | 0.0 (greedy) |
| Max retries per subtask | 2 |
| Max spot-checks per subtask | 1 |
| Prompt version | `prompts/v1/` |
| Random seed | 42 |

## Analysis plan

1. Report point estimates + 95% bootstrap CIs for F1, cost ratio, leakage rate.
2. Primary comparison: COLMo v0 vs each baseline (paired on same examples).
3. Hypothesis tests: one-sided where directional (H2, H4); two-sided for H1, H3.
4. No multiple-comparison correction for pre-registered hypotheses (5 tests); exploratory analyses labeled as such.
5. Publish all baselines including cloud-mini-workers regardless of outcome.

## Exclusions (not cherry-picked)

- Drop examples where local model OOMs (log count; report separately).
- Drop examples exceeding 10-minute timeout (log count).
- Do **not** drop examples where verifier escalates to cloud.

## Exploratory (not pre-registered)

- Pareto frontier plots (cost vs quality vs leakage)
- Per-subtask-type error breakdown
- Latency distributions on DGX Spark
- 8B vs 27B vs 35B-A3B model size sweep

## Commitment

Results section reports all pre-registered hypotheses even if null/negative. If H3 fails (verifier not load-bearing), paper reframes as negative result on verification value with positive privacy story if H4 holds.
