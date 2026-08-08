# COLMo implementation plan

The implementation is staged around falsifiable experiment gates. A phase is
not complete because code exists; it is complete when its artifact answers the
phase question with matched controls and auditable failures.

## Phase 1 — harness validity (delivered)

1. Normalize tasks, documents, evidence, citations, traces, and run records with
   strict schemas.
2. Validate configuration and versioned pricing before model construction.
3. Share one asynchronous model-client contract across deterministic, cloud,
   and local adapters.
4. Account separately for cloud input/output and local measured runtime.
5. Make dry runs independent of live caches and provider state.
6. Produce paired deterministic rows, call traces, manifests, and a report.
7. Gate the repository with Ruff, strict mypy, pytest, deterministic E2E, and
   wheel/source-distribution builds.

## Phase 2 — real-local static delegation (diagnostic complete; policy rejected)

Delivered:

1. Freeze document-disjoint QASPER development/validation/test memberships.
2. Preserve multi-gold answers, answer kinds, evidence, and unanswerable tasks.
3. Select a seeded 20-task development diagnostic with one question per paper
   across answer-kind, length, and evidence strata.
4. Run paired deterministic ceiling, real local-only, and static COLMo systems.
5. Validate exact document/chunk/evidence citations and retain failures.
6. Record stage tokens, configured costs, latency, source-boundary hashes, and
   provider-reported model identities.
7. Add per-cell checkpoints with config/data provenance and resumable execution.
8. Add paired document-cluster intervals, price sensitivity, break-even, and
   four-axis Pareto analysis.

Decision: **do not advance static COLMo to the frozen test split.** It retains
29.3% of the gold ceiling's F1 and is dominated by local-only on quality,
configured cost, cloud units, and latency. The supervisor must add corrective
capability before scale-up.

## Phase 3 — live-cloud corrective intervention

Required exit gates:

1. Pin a live cloud model/provider revision and record provider-reported tokens,
   latency, and a dated pricing source on the same 20 tasks.
2. Freeze the initial local responses so unverified, verified, retry, and
   escalation conditions replay identical worker outputs.
3. Implement typed verifier decisions and bounded cited-span context; distinguish
   deterministic locator validity from semantic support.
4. Label all natural pilot errors and verifier outcomes: false accept, false
   reject, correct rejection, corrected retry, escalation, and operational
   failure.
5. Enforce task/stage budgets and retain all failed tasks in primary aggregates.
6. Demonstrate that at least one corrective policy is nondominated on a
   quality–cost–latency axis before any test access.

## Phase 4 — generalization

Only after Phase 3 passes:

1. Add a second long-document dataset with materially different answer and
   document characteristics.
2. Compare at least two immutable local worker revisions/capability levels.
3. Run a repeatability subset despite temperature zero and interleave systems to
   reduce endpoint drift.
4. Freeze the complete run matrix, analysis code, prompts, pricing, and serving
   provenance before the final validation run.
5. Open the frozen test membership once for the final experiment and publish all
   pre-registered outcomes, including negative ones.
