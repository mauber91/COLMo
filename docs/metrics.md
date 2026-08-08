# Metrics

All aggregates use the same failure-inclusive task set unless explicitly labeled otherwise. Let `C` denote a system and `B` cloud-only on matched tasks.

| Metric | Formula | Interpretation / caveat |
|---|---|---|
| Exact match | `1[prediction == a gold answer]` after documented normalization | Strict; report alongside F1. |
| Token F1 | harmonic mean of token precision and recall against the best retained gold | Current QASPER harness uses normalized multi-gold F1; preserve answer kind. |
| Quality retention | `quality(C) / quality(B)` | Undefined or unstable if the baseline quality is zero. Not a claim of equivalence. |
| Cloud-token reduction | `1 - cloud_tokens(C) / cloud_tokens(B)` | Separate input, output, and cached tokens; not total cost. The deterministic diagnostic uses whitespace-token estimates and calls them cloud units. |
| Total cost | cloud + local inference + retrieval/embedding + reranking + retries | State pricing scenario and date. |
| Cost reduction | `1 - total_cost(C) / total_cost(B)` | Never infer from cloud tokens alone. |
| Cost per successful task | `total_cost / successful_tasks` | Report task-completion denominator and failures. |
| Quality per dollar | `quality / total_cost` | Sensitive to cost assumptions. |
| Latency | end-to-end wall time; also per-stage p50/p90/p95 | Include queueing, retries, and failures. |
| Cloud exposure | source-derived bytes/tokens in cloud-bound inputs divided by source bytes/tokens | Exposure is not a privacy guarantee. |
| Canary exposure | unique injected canaries literally present in cloud-bound inputs / unique injected canaries | Probe only; record by stage and do not inspect cloud outputs as a substitute. |

Later delegated studies additionally report: local-delegation share, escalation and retry rates, verifier acceptance/rejection, valid-citation rate, unsupported-claim rate, and retrieval evidence recall. Verification precision is `correctly_rejected_bad_outputs / all_rejected_outputs`; verification recall is `correctly_rejected_bad_outputs / all_bad_outputs`. Marginal escalation value is `quality_gain_from_escalation / added_escalation_cost`.

For system comparisons, calculate per-task paired deltas first. Report arithmetic means and medians for cost, tokens, and latency, plus bootstrap 95% confidence intervals clustered by source document. Pareto analysis treats quality, total cost, cloud tokens, and latency jointly; a system is dominated only when another is at least as good on all selected dimensions and better on one. Missing/failed tasks remain in the primary denominator.
