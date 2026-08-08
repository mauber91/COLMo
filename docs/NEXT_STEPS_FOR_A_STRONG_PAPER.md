# Research roadmap after the QASPER diagnostic

## Decision from the 2026-08-08 pilot

The 20-paper development diagnostic is complete. It falsifies the useful form
of the current static policy: static COLMo retains 29.3% of the deterministic
gold ceiling's F1 and is dominated by local-only on quality, configured cost,
cloud units, and latency.

This is not a failed project; it is a successful go/no-go gate. The paper should
now ask when cloud intervention corrects enough local errors to justify its
overhead. It should not claim that static decomposition alone saves money.

## Controls now in place

- Official multi-gold QASPER normalization and document-disjoint memberships.
- Seeded, checksummed, document-diverse development selection.
- Failure-inclusive rows and explicit citation-failure taxonomy.
- Provider-reported local model identity and measured per-call latency.
- Document-cluster bootstrap intervals and local-price sensitivity.
- Provenance-matched resumable checkpoints.
- Typed request/citation/run contracts, strict type checking, and tested reports.
- An abstract and technical report whose claims match the artifacts.

## Next critical experiment

Use the existing 20 tasks and freeze every initial local response. Add:

1. A real cloud-only baseline with immutable model identity and provider usage.
2. Deterministic-only validation as the zero-cloud verifier condition.
3. A semantic verifier that sees bounded context around the cited span.
4. A bounded retry and escalation policy.
5. A no-verifier replay over the exact same initial worker output.

Manually label every natural local error and every verifier decision, blinded to
condition where practical. Report detection recall, false-reject rate,
correction rate, incremental cloud tokens/cost, and added latency. A verifier
that rejects errors but does not correct final answers is not sufficient.

## Go/no-go gate

Do not touch the frozen test split unless one corrective condition is
nondominated on at least one meaningful quality–cost–latency axis and the
improvement survives failure-inclusive paired analysis. If no condition passes,
publish the negative systems study or stop the line.

## Reproducibility gaps to close before a paper claim

- Public local model repository and immutable revision.
- Quantization, power mode, measured power, electricity assumptions, and
  hardware amortization separated from the current cloud-equivalent rate.
- Live cloud provider revision, billing-token usage, latency, and pricing date.
- Repeatability runs and endpoint-drift/interleaving policy.
- Blinded semantic answer/evidence audit with labels and adjudication protocol.
- A second long-document dataset before generalization.
- One frozen run matrix and one command that regenerates every paper table.

## Claim discipline

Use “configured cost scenario,” “estimated cloud units,” and “exact source
linkage” for the current artifact. Do not use “deployment savings,” “billing
tokens,” “semantic verification,” “safe,” or “private.” Preserve the original
pre-registration and date every correction or exploratory addition.
