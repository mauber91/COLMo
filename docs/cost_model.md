# Cost model

COLMo reports total cost, not just cloud API spend. A run selects a versioned pricing scenario with an evaluation date and records it in the run manifest. Configuration values are estimates, not permanent provider prices.

## Components

`total_cost = cloud_input + cloud_output + cloud_cached_input + local_inference + retrieval + reranking + retries + failed_calls`.

Cloud components use provider-reported token counts where available and the scenario's per-million-token rates. Local inference must use one declared method:

- **Owned-hardware marginal:** measured GPU/CPU power × electricity price × runtime.
- **Amortized hardware:** marginal electricity plus `(hardware cost / useful lifetime hours) × runtime`.
- **Cloud-equivalent:** GPU-hour market price × runtime.

Report at least owned-hardware marginal, one-year amortized, three-year amortized, and cloud-equivalent scenarios when local execution is part of a comparison. Include model loading, idle allocation policy, queueing policy, and whether shared hardware cost is allocated. If a component is unknown, report it as excluded rather than silently treating it as zero.

## Pricing provenance

The manifest records provider/model identifiers, pricing-source URL or local registry version, retrieval/embedding rates, electricity price and location/date, hardware purchase cost, lifetime hours, measured power method, and cache treatment. Cached cloud input must be separate from ordinary input. Costs caused by malformed output, retries, timeouts, and escalation belong to the system that incurred them.

## Interpretation

Cloud-token reduction is a diagnostic, not evidence of lower total cost. Cost per successful task and quality-versus-cost plots must include failed tasks under the primary analysis. Sensitivity tables should show whether conclusions change across local-cost assumptions and must not describe local inference as free.
