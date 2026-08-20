# Evaluation protocol

## Scope

COLMo evaluates whether cloud-supervised local work changes the paired
quality–cost–communication–latency trade-off. The current QASPER artifact is an
exploratory development diagnostic with a deterministic gold-backed ceiling; it
is not a live-cloud hypothesis test.

## Dataset controls

- Use the official QASPER development source and record its byte-level SHA-256.
- Preserve all usable answer annotations, answer kinds, evidence, and
  unanswerable semantics.
- Assign complete papers, not questions, to development, validation, and test.
- Select the diagnostic only from development membership and at most one
  question per paper.
- Freeze selection seed, IDs, strata, and source/split hashes before execution.
- Never send reference answers or gold evidence to a model or router feature.
- Do not access frozen test membership until the development/validation gate is
  passed and the final matrix is frozen.

## Paired systems

Every compared system receives the same task IDs, document text, answer-format
contract, decoding configuration, timeout, grader, and failure policy. Record
unavoidable provider differences such as context limits. A comparison is
invalid if task membership, labels, prompt version, or failure treatment differ.

The current three systems are:

1. a deterministic gold-backed cloud-only ceiling;
2. a real local-only full-document worker;
3. deterministic planning/synthesis around the same local worker with exact
   citation gates.

The ceiling's answer quality is oracle by construction. Its reproducible
whitespace-token estimates are reported as cloud units, not provider billing
tokens. Future live-cloud conditions must use provider-reported usage and
immutable model/provider identity.

## Required records

The invocation manifest records commit and dirty-source identity, runtime,
command, config/data/split/pricing/lock hashes, prompt-bundle hash, selected
systems, secret-free validated config, and configured/served model identities.

Each call record retains parent task/subtask, stage, tier, model, tokens, cost,
latency, structured-output validity, request hash, and source-boundary byte
counts. Each system/task checkpoint contains the row, typed run record, and raw
typed result plus config/data provenance and a digest covering pricing, prompts,
split membership, the dependency lock, installed package contents, and source
state.

## Failure policy

Primary analysis is failure-inclusive. Timeout, provider, OOM, parsing,
planning, synthesis, and citation-gate failures receive zero task quality and
retain observed cost/latency. When a failed cloud request has no reported token
usage, the zero-valued estimate is explicitly marked incomplete. A
completed-case view may be secondary only. All systems must contain identical
task IDs; duplicates or unmatched pairs are an
error.

## Metrics and uncertainty

- Multi-gold normalized token F1 and exact match.
- Cloud/local input/output tokens or explicitly labeled estimated units.
- Configured total cost and cost per successful task.
- Model latency, operational failures, delegation share, exact citation
  validity, and exact source-link evidence validity.
- Paired candidate-minus-baseline deltas and quality-retention ratio.
- 10,000 seeded percentile bootstrap resamples clustered by source paper.
- Local-runtime price sensitivity and break-even GPU-hour rate.
- Pareto status over quality (maximize), cost, cloud communication, and latency
  (minimize).

Exact citation validity is not semantic entailment. Token F1 is not sufficient
for a final paper claim; a future live study requires blinded answer/evidence
labels and adjudication.

## Reproduction

```bash
make sync
make check
make qasper-pilot
uv run colmo doctor \
  --config configs/experiments/phase2-qasper-qwen-diagnostic.yaml \
  --online
make phase2-qasper
```

An interrupted run resumes with `make phase2-qasper-resume`; provenance
mismatches fail before any checkpoint is reused.
