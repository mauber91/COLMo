# ADR 0001: Phase 1 boundaries for a defensible baseline

**Status:** Accepted  
**Date:** 2026-07-26

## Decision

Phase 1 is limited to a reproducible QASPER document-QA skeleton with typed harness components, deterministic mock execution, cloud-only and local-only baselines, per-call accounting, and a small end-to-end pilot. It is not a claim that cloud-supervised delegation already improves quality or cost.

The experiment treats cloud supervision as a delegation hypothesis: local workers may read and extract high-volume context while a cloud model plans, verifies, selectively escalates, and synthesizes. Local execution has an explicit cost model. Cloud exposure is secondary and is measured at the request boundary, not inferred from cloud output.

## Consequences

- No learned router is introduced before static and transparent rule-based policies are evaluated on validation data.
- No live result is called frozen or compared across systems without immutable task IDs, dataset checksum, prompt/config/model manifests, and matched task runs.
- No verification, escalation, or ablation result is interpreted causally unless the paired inputs and failure policy are held fixed.
- Dashboard work is deferred until the command-line experiment, trace, evaluation, report, and failure-analysis path is stable.

## Alternatives considered

Building a dashboard or learned router first would create attractive but weak evidence because the baseline, accounting, and leakage controls are not yet stable. Treating local inference as zero cost would answer an API-spend question rather than the stated total-cost question.
