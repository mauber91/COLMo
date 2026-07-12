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
