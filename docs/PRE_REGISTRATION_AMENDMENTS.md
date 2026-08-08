# Pre-registration amendments

This file records post-registration corrections and exploratory additions. The original
`PRE_REGISTRATION.md` remains unchanged.

## 2026-07-10 — Cloud exposure accounting correction

**Classification:** correction of an implementation and measurement defect, made before the
live multi-system Domain B pilot.

**Reference state:** commit `47ebbbc` (the repository also contained uncommitted documentation
and pilot-output flushing changes when this correction began).

The original harness accepted caller-supplied boundary byte counts, sometimes labeled every
injected canary as sent even when it was absent from the request, and detected canaries in cloud
responses. Those behaviors did not measure exposure at the local-to-cloud boundary.

The corrected primary terminology is **cloud exposure**. For every cloud request, the harness now
derives the following from the deterministic JSON body actually transmitted:

- request bytes and API-reported input tokens;
- SHA-256 of the request body for trace auditing;
- source-derived bytes explicitly embedded in the request;
- injected canaries literally present in the request;
- stage-level totals for calls, input tokens, request bytes, and source-derived bytes.

The existing `canaries_leaked` and `canary_leakage` result fields remain temporary compatibility
aliases for `canaries_exposed` and `canary_exposure`. They must not be interpreted as detection in
cloud output or as a complete privacy guarantee.

This correction does not change H4's directional comparison, but it changes its operational
measurement from cloud-output canary occurrence to literal cloud-input canary exposure. Results
produced by the previous implementation are not valid for H4 and should not be pooled with results
from the corrected harness.

## 2026-07-12 — QASPER multi-gold evaluation correction

**Classification:** correction of an evaluation implementation defect, made before the live
multi-system Domain B pilot.

The loader previously selected the first usable annotation and discarded unanswerable questions.
It now preserves every usable annotation, records answer kinds (`free_form`, `extractive`,
`yes_no`, or `unanswerable`), retains the source document ID, and keeps unanswerable questions
with an explicitly empty gold-answer set. F1 and exact match are scored against the best retained
annotation for each question; an empty prediction is correct for an unanswerable question.
Pilot summaries also report results by answer kind. Existing single-string `gold_answer` consumers
remain supported as a compatibility view of the first annotation.

Subsets generated before this correction should be regenerated so their JSONL rows contain the
multi-gold metadata. Results from the old single-gold evaluator must not be pooled with corrected
results.

## 2026-08-08 — Failure-inclusive primary analysis correction

**Classification:** correction of an analysis defect, made before any live
cloud multi-system pilot or frozen-test access.

The original exclusion rule dropped local OOMs and examples exceeding the
timeout. That policy can make the local/delegated conditions appear better by
removing their hardest operational failures. The corrected primary analysis is
intention-to-treat-style: timeout, provider, parsing, OOM, and citation-gate
failures remain in the paired task set, receive zero task quality, and retain
their observed cost and latency. Completed-case analysis may be reported only
as a labeled secondary diagnostic.

This correction changes the exclusion policy in the original registration. It
does not change task membership, system outputs, or the directional hypotheses.
Results using the old failure exclusion must not be pooled with corrected
failure-inclusive aggregates.

## 2026-08-08 — Deterministic-ceiling QASPER diagnostic

**Classification:** exploratory engineering diagnostic, not a pre-registered
hypothesis test.

Before credentials and immutable identity for a live cloud supervisor were
available, the project ran 20 QASPER development questions from 20 distinct
papers through a gold-backed deterministic cloud-only ceiling, a real Qwen-based
local worker, and deterministic-cloud/static-COLMo orchestration. The selection
was frozen before observing system outputs and covers answer kind, document
length, and evidence count.

The deterministic ceiling has oracle answers, fixed 25 ms latency, and
whitespace-token estimates. It cannot support H1/H2 live-cloud claims. Its role
is to diagnose the local path, orchestration overhead, failure handling, cost
sensitivity, and experiment infrastructure. The diagnostic adds seeded paired
bootstrap intervals clustered by paper and a Pareto analysis; both are
exploratory until a live-cloud run is frozen.
