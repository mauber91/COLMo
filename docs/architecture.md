# COLMo architecture

## Design target

COLMo is a cost-arbitrage experiment, not a privacy system and not a new model.
It tests whether high-volume reading can move to an inexpensive local worker
without spending the savings on cloud supervision or losing too much answer
quality.

The current implementation deliberately uses static, inspectable routing. A
learned router would add a confound before the basic cost and failure behavior
is understood.

## End-to-end data flow

```text
Task(question, documents, grading labels)
  │
  ├─ inference view: question + documents; labels withheld from model inputs
  │
  ├─ cloud planner
  │    input: question, document IDs/titles/section IDs
  │    output: StaticPlan[StaticPlanItem]
  │    fallback: one deterministic extraction task on parse failure
  │
  ├─ static router
  │    rejects unknown document IDs
  │    falls back to all task documents if the plan names none
  │
  ├─ local extractor (one call per route)
  │    input: question, instruction, token-attributed source chunks
  │    output: EvidenceFinding(answer, confidence, citations)
  │
  ├─ deterministic citation gate
  │    validates document ID, canonical chunk ID, and exact evidence text
  │    normalizes an unambiguous short chunk suffix to its canonical ID
  │
  ├─ cloud synthesizer
  │    input: answers, confidence, and validated source locators only
  │    output: SynthesisOutput(answer, citations)
  │
  ├─ final citation gate
  │    rejects locators not present in validated local evidence
  │
  └─ evaluation
       joins the answer with grading labels outside the model path
       records failures as zero-quality outcomes with incurred usage/cost
```

## Modules and interfaces

### Domain contracts

`colmo.schemas` is the shared interface for documents, tasks, evidence,
citations, delegated work, verification decisions, trace events, and run
records. Pydantic models forbid unknown fields and validate cross-field
invariants such as evidence provenance and complete offset ranges.

This interface prevents model-provider payload shapes from leaking into
systems or evaluators. JSONL artifacts use the same contracts as in-memory
execution.

### Model-client seam

`ModelClient.generate(messages, generation_config)` is the asynchronous seam.
There are multiple real adapters, which justifies it:

- `CloudAdapter`: OpenAI-compatible HTTP with exact request serialization,
  provider token usage, cache accounting, timeouts, and configured token cost.
- `LocalAdapter`: the same protocol plus placeholder bearer-token behavior and
  measured wall-time GPU-cost estimation.
- deterministic adapters: controlled responses, latency, malformed JSON, and
  timeout scenarios for tests and counterfactual controls.

The older synchronous interface remains only for Phase 1 and the isolated v0
pilot. New orchestration uses the asynchronous interface directly.

### Static COLMo system

`StaticCOLMoSystem` owns planning, route normalization, local extraction,
citation validation, synthesis, and failure conversion. Callers need only a
cloud adapter, a local adapter, generation/chunking configuration, and a
normalized task. This keeps algorithmic invariants and their tests local to one
module.

Structured-output failures are visible in traces. Planner parse failure uses a
deterministic fallback; local extraction or synthesis failures become typed
task results rather than disappearing from aggregates. The distinction is
intentional: a fallback plan can still exercise the system, while an uncited
answer cannot support a source-grounded result.

### Evaluation and artifacts

`evaluate_phase2` requires exactly one row per paired task and system. It
rejects duplicate rows, unsupported systems, missing required fields, and
unmatched task sets before computing an aggregate. Failures remain in the
denominator.

Every invocation writes human and machine views of the same run plus a
`RunManifest`. Request-boundary records store byte counts and SHA-256
fingerprints rather than raw prompts. Exact full-document transmission is
reported separately from total request bytes.

Long endpoint runs are checkpointed at the `(system, task)` cell. A checkpoint
contains the per-task row, typed `RunRecord`, and raw typed result. Resume first
matches experiment ID, config SHA-256, and dataset SHA-256, then rejects
duplicate or unexpected cells before reusing anything.

Paired inference resamples source-document clusters rather than assuming every
question is independent. The analysis reports quality, cost, cloud-unit, and
latency deltas plus a quality-retention ratio. Measured local runtime is
repriced across fixed GPU-hour scenarios, and Pareto status is computed over
quality, configured cost, cloud communication, and latency.

## Cost accounting

Cloud token cost and local runtime cost are separate terms. The local adapter
uses observed call latency under a selected GPU-hour scenario; the pricing
registry can represent electricity, amortized hardware, or cloud-equivalent
rates. These are evaluation scenarios, not universal prices.

The 20-paper QASPER diagnostic shows that long inputs can amortize cloud
communication but do not solve the quality problem. Static COLMo reduces the
configured cloud units yet is dominated by local-only: the deterministic
planner and echo synthesizer add no corrective capability. A useful supervisor
must measurably verify, retry, reason, or escalate.

The deterministic cloud adapter counts reproducible whitespace-separated
units. They are suitable for paired harness diagnostics but are not provider
billing tokens. Live-provider runs must use provider-reported usage.

## Observability and debugging

Each model event records tier, operation, model identity, tokens, cached input,
latency, estimated cost, structured-output validity, and a request fingerprint.
System events record validation failures without pretending they are provider
calls. `colmo doctor` checks input files, prompt hashes, pricing keys, endpoint
reachability, and the configured local model alias before a costly run.

The Qwen diagnostic records the configured alias, provider-reported completion
identity, serving-engine string, context limit, and hardware description.
Known gaps remain explicit: public weight revision, quantization, power mode,
queue time, and full end-to-end allocation cost are not exposed by the current
endpoint and block model-level reproduction.

## Why there is no dashboard or analysis notebook

ADR-0001 keeps the tested command-line experiment, trace, evaluation, and
failure-analysis path ahead of presentation work. Reports are generated by
ordinary tested Python so a reviewer can trace every table cell to JSONL rows.
A notebook becomes useful for future exploratory figures; it is not needed for
the current analysis, which is generated by tested modules from JSONL rows.
