# COLMo research plan (post-diagnostic)

## Research question

When does scarce cloud-model work improve local long-document inference enough
to justify its cloud communication, dollar cost, and latency?

COLMo is a measurement project, not a novel decomposition claim. Its economic
objective is total configured cost at an explicit quality/failure level.
Privacy is outside the primary claim.

## Evidence so far

The frozen 20-paper QASPER development diagnostic compares a deterministic gold
ceiling, a real Qwen-based local-only worker, and static COLMo. Static COLMo
reduces estimated cloud units relative to the ceiling but retains 29.3% F1 and
is dominated by local-only across quality, cost, cloud units, and latency.

Decision: static planning plus echo synthesis does not advance to the frozen
test split.

## Next causal question

Does a real cloud intervention correct local errors? The next experiment must
freeze each initial local output, then replay it through:

1. no verification;
2. deterministic schema/citation validation only;
3. bounded semantic evidence verification;
4. one retry;
5. targeted escalation.

This design isolates the intervention from local serving variation. A cloud-only
baseline on the identical tasks supplies the real quality, usage, latency, and
cost reference.

## Primary estimands

- Final-answer F1 and exact match, failure-inclusive.
- Paired quality delta and quality-retention ratio.
- Total configured cost and cost per successful task.
- Provider-reported cloud input/output/cached tokens.
- Local runtime, end-to-end latency, and operational failures.
- Verifier detection recall, false-reject rate, and end-to-end correction rate.
- Incremental cloud tokens, cost, and latency per corrected error.

All intervals resample source-document clusters. Failures remain in the primary
denominator with zero quality and observed resource use.

## Gate to a full study

A corrective policy must become nondominated on at least one meaningful
quality–cost–latency axis on development data. Before any final evaluation,
also pin public model revisions and serving details, run repeatability trials,
add blinded semantic labels, and add a second long-document dataset.

The immutable hypotheses live in `docs/PRE_REGISTRATION.md`; corrections and
exploratory additions live in `docs/PRE_REGISTRATION_AMENDMENTS.md`.
