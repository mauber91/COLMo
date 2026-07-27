# COLMo implementation plan

The work is intentionally staged around the research claim: establish matched, reproducible baselines before adding delegation complexity.

## Phase 1 — delivered

1. Keep the existing compact package structure while adding explicit domain, configuration, pricing, evaluation, and CLI boundaries.
2. Normalize tasks with Pydantic schemas for documents, evidence, citations, delegated work, verification, traces, and complete run records.
3. Validate experiment and pricing configuration before model construction.
4. Provide a provider-neutral asynchronous `ModelClient` protocol while retaining synchronous compatibility with the current systems.
5. Replace cache-sensitive dry-run behavior with programmable deterministic mock clients and failure scenarios.
6. Account separately for cloud input/output and local input/output, plus cloud token cost and local GPU-runtime cost.
7. Implement exact-match/F1 and the specified quality, cost, cloud-token, verification, escalation, successful-task, and Pareto formulas.
8. Run a fixed five-task cloud-only/local-only experiment and generate paired JSON, JSONL traces, and a Markdown report.

## Phase 2 — active

Delivered engineering:

1. Publish a checksummed, document-disjoint QASPER development/validation/frozen-test manifest (84/30/36 tasks).
2. Run cloud-only and local-only baselines through normalized `Task`, `TraceEvent`, and `RunRecord` contracts.
3. Implement static delegation: cloud plans from metadata, the GX10 reads token chunks locally, and cloud synthesis receives only answers plus canonical source locators.
4. Require structured local findings with exact evidence and validated document/chunk citations.
5. Record per-stage cloud/local tokens, configured cost, latency, structured-output validity, request hashes, and exact full-source bytes crossing the cloud boundary.
6. Complete a five-task GX10 smoke using the `qwen36-ultimate` alias (served as `aeon`) with zero protocol or structured-output failures.

The smoke uses a deterministic cloud supervisor to isolate the real GX10 integration. It is not a live-cloud quality comparison or a final QASPER result. On this deliberately small fixture, static COLMo retained 47.8% of the deterministic ceiling F1, increased cloud tokens by 78.7%, and increased configured total cost by 408.7%. These measurements identify optimization work; they are not a savings claim.

## Phase 2 exit gates before Phase 3

1. Configure a live cloud supervisor and confirm its immutable model/provider identity.
2. Run a 20–30 task development pilot stratified by document length, answer kind, and evidence count using the committed document-level split.
3. Reduce or justify planner/synthesis overhead against the matched live cloud-only baseline and enforce a per-task budget.
4. Audit request-boundary traces, citation normalization, and representative failures; retain all failed tasks in aggregates.
5. Freeze the Phase 2 prompt/config/pricing snapshot and record a go/no-go decision for verification and escalation.

## Prioritized Phase 3 work

1. Add typed verifier decisions, targeted escalation, retry/timeout policies, and failure taxonomy labels.
2. Compare unverified static COLMo with deterministic, local, and cloud-verifier policies on the same development tasks.
3. Add evidence/citation grading, failure-inclusive aggregation, and verifier precision/recall.
4. Tune only on development/validation; keep the frozen test manifest unopened until the final evaluation phase.
