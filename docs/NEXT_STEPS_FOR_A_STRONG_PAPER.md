# What I Would Do Next to Build a Strong COLMo Paper

## Bottom line

COLMo has the ingredients for a good empirical paper: a crisp systems question, a credible prior-work anchor, an unusually important control (`cloud-mini-workers`), a real local deployment, and a willingness to publish negative results. The strongest paper is not “we invented cloud–local delegation.” It is:

> **A controlled study of when verifier-gated local execution is preferable to unverified local delegation and cheap cloud workers, measured across quality, cloud exposure, cost, and latency.**

The project is not ready for a full experiment yet. Several current measurements do not implement the claims precisely enough, and a full run now could produce expensive but non-defensible results. Fix measurement validity first, run a small diagnostic pilot, and let that evidence determine the final paper claim.

## The four questions the paper must answer

1. **Does local execution occupy a useful Pareto region?** Compare task quality, dollar cost, latency, and private-context exposure—not cloud tokens alone.
2. **When does verification improve outcomes?** Measure corrected errors, false rejects, retries, escalations, added cloud exposure, cost, and latency.
3. **Does verification still help as the local model becomes stronger?** A verifier that only helps an artificially weak worker is a narrower result than one that helps across capability levels.
4. **What privacy benefit is actually achieved?** Distinguish raw-context exposure, sensitive-span exposure, and literal canary transmission. Do not call absence of a canary in a cloud response “no leakage” when the canary was sent in the prompt.

## Phase 0 — Freeze the scientific record before changing anything

1. Tag or record the exact current commit, prompt hash, config, model identifiers, server settings, dataset checksum, and date.
2. Keep `docs/PRE_REGISTRATION.md` immutable. Add a dated amendment rather than silently changing it. Classify every subsequent change as either:
   - correction of an implementation or measurement defect;
   - pre-registered analysis;
   - exploratory analysis.
3. Resolve model naming. Record the exact model repository/revision, quantization, serving engine/version, context length, decoding settings, and hardware power mode. An endpoint alias such as `qwen36-ultimate` is not reproducible.
4. Replace the abstract’s result-like future claims until results exist. The final abstract should contain numerical findings and confidence intervals, not planned thresholds.

**Exit criterion:** a machine-readable run manifest can reconstruct any result row.

## Phase 1 — Repair construct and measurement validity

These are blockers for a defensible full run.

### 1. Correct the privacy accounting

The current implementation can count whether a canary appears in cloud output, even though privacy exposure occurs when text is placed in a cloud-bound input. It also sometimes logs all example canaries as “sent” regardless of whether the transmitted excerpt contains them.

For every cloud call, log the exact serialized cloud-bound payload (or a salted hash plus a local audit artifact if logs themselves are sensitive), then compute:

- total boundary bytes and tokens;
- fraction of raw document bytes/tokens exposed;
- whether each injected canary was present in the input;
- whether answer-relevant evidence was exposed;
- exposure by stage: decompose, verify, escalate, synthesize;
- unique exposure and repeated exposure.

Call this **cloud exposure**, not privacy preservation. Canaries are a probe, not a complete privacy model. Add a realistic sensitive-entity benchmark or labeled PII spans if feasible; otherwise make the limitation prominent.

### 2. Use the official dataset semantics and scoring

The current QASPER loader selects the first usable annotation and the metric uses one gold string. QASPER has multiple answer types and annotations, so the paper should preserve all gold annotations and use an official or faithfully reproduced evaluation procedure. Report results by answer type (extractive, abstractive/free-form, yes/no, and unanswerable if included).

Also:

- sample at the paper/document level or use cluster-aware confidence intervals, because multiple questions may share a document;
- define inclusion and exclusion rules before looking at system outcomes;
- retain unanswerable questions unless there is a principled reason not to;
- prevent verbose-answer style from dominating token F1 by enforcing a shared answer format and adding a semantic correctness audit on a blinded stratified sample;
- report paired per-example deltas, not only macro means.

### 3. Fix routing so the comparison tests orchestration, not accidental chunk selection

The cloud supervisor currently sees “titles” made from the first eight words of each chunk and selects one chunk per subtask. For scientific papers, those strings are often section fragments with little retrieval value. This risks making COLMo a test of blind chunk guessing.

Use one clearly specified retrieval regime shared by all decomposition systems:

- local lexical or embedding retrieval with fixed top-*k*;
- local map-over-chunks followed by reduction; or
- true section metadata where available.

Measure retrieval recall of gold evidence separately. Give MinionS-style, COLMo, and cloud-mini systems identical candidate chunks and decomposition outputs wherever possible. Cache/freeze the decomposition per example so worker and verifier comparisons are paired and are not confounded by different plans.

### 4. Make verification a real, auditable intervention

The verifier currently receives only the first 500 characters of a selected chunk, regardless of where the worker’s cited evidence occurs. This can create systematic false rejects. Before any cloud call, perform deterministic local checks:

1. JSON/schema validity;
2. exact or normalized evidence-span membership in the source chunk;
3. evidence location extraction;
4. bounded context around the cited span for cloud semantic verification.

Log a verdict for every stage and every attempt. The full and no-verifier systems should share the same initial worker output; verification should be replayable on frozen outputs. Otherwise stochastic or serving variation can be mistaken for verifier impact.

The current `minions-style` and `colmo-no-verifier` conditions are behaviorally close enough to be redundant. Define one faithful unverified-delegation baseline and document precisely how it matches the cited system; reserve “no verifier” for the paired ablation of COLMo.

### 5. Repair statistical claims

Replace threshold-only interpretations with estimands and uncertainty:

- paired bootstrap confidence intervals, clustered by source document;
- confidence interval for the quality-retention ratio;
- confidence intervals for cost, latency, and exposure deltas;
- verifier precision, recall/catch-rate, false-reject rate, and correction rate;
- failure-inclusive primary analysis, with timeout/OOM rates reported as outcomes rather than silently dropping hard cases.

Dropping OOMs and timeouts can favor the local system. Use an intention-to-treat-style primary analysis in which operational failures count as task failures, plus a secondary completed-case analysis.

**Exit criterion:** unit tests contain adversarial cases for privacy accounting, multi-gold scoring, evidence outside the first 500 characters, repeated document IDs, malformed JSON, timeout/OOM handling, and verifier retries/escalations.

## Phase 2 — Run a diagnostic pilot, not a miniature final paper

Run 20–30 examples selected to cover document length, answer type, and evidence position. Start with only the comparisons needed to diagnose the system:

1. cloud-only;
2. local-only;
3. unverified local delegation;
4. verifier-gated local delegation;
5. cloud-mini workers;
6. naive local preprocessing.

Before running, define go/no-go gates:

- retrieval recall is high enough that routing is not the dominant failure;
- the cloud-only prompt and scoring produce a credible quality ceiling;
- privacy accounting passes hand-audited traces;
- at least some natural worker errors are detected and corrected by verification;
- full COLMo beats naive preprocessing on at least one meaningful axis without being dominated on all others;
- projected time and dollar cost fit the study budget.

Manually audit every pilot failure, blinded to system name where practical. Build a compact error taxonomy: retrieval miss, decomposition error, worker extraction error, unsupported evidence, verifier false accept, verifier false reject, synthesis error, and operational failure.

**Decision gate:** if verification rarely encounters natural errors, do not claim that it is load-bearing. Reframe the study around the conditions under which it helps and add a controlled fault-injection experiment as a secondary mechanism test.

## Phase 3 — Choose the paper’s scope from pilot evidence

### Recommended scope

Favor depth over three superficially implemented domains. A strong version can use:

- QASPER plus a second long-document QA dataset with materially different document/answer characteristics;
- two or three local worker capability levels;
- a verifier-stage and verifier-budget ablation;
- natural-error analysis plus controlled corruption;
- the cloud-mini control.

This is more coherent than rushing code localization and tool workflows into the paper. Add another domain only if it uses mature evaluation, a faithful baseline, and enough examples for paired inference.

### Factorial experiment that directly tests the thesis

Vary:

- worker location: local vs cloud-mini;
- worker capability: small, medium, strong;
- verification: none, deterministic-only, cloud semantic check, retry/escalation;
- task difficulty: document length, evidence depth, answer type, and multi-hop requirement.

This design can show *when* verification pays for itself, which is a stronger contribution than one aggregate delta.

### Verifier evaluation

Create a blinded annotation protocol before labeling. Sample worker outputs across systems and difficulty strata. Have annotators label answer correctness, evidence support, and whether retry/escalation is warranted. Report agreement and adjudication.

Measure:

- detection recall among genuinely bad delegations;
- false-reject rate among good delegations;
- end-to-end correction rate after retry/escalation;
- incremental cloud tokens, cost, exposure, and latency per corrected error;
- performance on natural failures separately from synthetically corrupted outputs.

Controlled corruptions are useful to probe mechanisms, but they should not be mixed with natural-error catch-rate.

## Phase 4 — Execute the full study reproducibly

1. Implement one resumable experiment runner rather than separate pilot/full logic.
2. Store one immutable row per example × system × replicate, plus per-call stage records.
3. Pin decomposition and initial worker outputs for paired ablations.
4. Precompute the run matrix and expected number of calls.
5. Randomize or interleave system execution to reduce temporal API/server effects.
6. Record endpoint errors, queue time, retries, cache hits, and missingness.
7. Run at least a small repeatability subset even at temperature zero; serving systems can still vary.
8. Generate all tables and figures from a single analysis script/notebook with environment lockfile and data checksums.

Primary figures:

1. quality vs actual dollar cost, with cloud exposure encoded separately;
2. quality vs fraction of source tokens exposed to cloud;
3. verification benefit/cost by worker capability and task difficulty;
4. verifier error-flow diagram: accepted, false accepted, rejected, corrected, escalated;
5. latency distributions and failure rates.

Primary tables:

1. all systems with quality, cloud tokens, dollars, latency, exposure, and operational failures;
2. paired deltas and clustered 95% confidence intervals;
3. verifier precision/recall/false-reject/correction metrics;
4. ablations by verifier stage and budget.

## Phase 5 — Write the paper around findings, including negative ones

Write the results section first, then the introduction. The introduction should promise only what the data supports.

An effective contribution list would be:

1. a controlled cost–quality–latency–exposure comparison of local workers and cheap cloud workers under a shared delegation protocol;
2. a paired causal ablation of verifier gating, including its errors and overhead;
3. an empirical map of the regimes in which verification and local execution are useful;
4. an open, reproducible harness and trace-level accounting methodology.

Avoid claims such as “private,” “safe,” “near-zero cost,” or “verification makes offloading reliable” unless operationalized and directly supported. “Lower marginal API spend” and “reduced cloud exposure under our threat model” are safer and more precise.

Give negative findings a real interpretation:

- if cloud-mini dominates cost and quality, quantify the price of reduced exposure;
- if verification does not improve average quality, identify the worker/task regimes where it does and quantify its false-reject overhead;
- if naive preprocessing is competitive, explain when orchestration complexity is unjustified;
- if local-only is strong, show whether the cloud supervisor is necessary at all.

## Minimum artifact checklist before submission

- immutable preregistration plus dated amendments;
- exact model revisions and serving configuration;
- dataset construction script, hashes, and multi-gold evaluator;
- full prompts and schemas;
- resumable runner and locked run matrix;
- trace-level cloud exposure accounting;
- failure-inclusive results;
- cluster-aware confidence intervals;
- blinded verifier annotation guide and labels;
- one-command table/figure generation;
- cost-pricing snapshot with date;
- hardware, energy, and amortization assumptions clearly separated from API spend;
- limitations and threat model that state what canaries do and do not establish.

## Practical priority order

1. Fix privacy accounting and tests.
2. Fix QASPER gold representation/evaluation and document-level statistics.
3. Replace blind chunk selection with a shared, measured retrieval regime.
4. Refactor verification around deterministic evidence checks and cited-span context.
5. Make no-verifier a paired replay ablation and remove/redefine redundant baselines.
6. Add failure-inclusive analysis and clustered paired confidence intervals.
7. Run a stratified 20–30 example diagnostic pilot.
8. Perform a full blinded error audit and choose the final claim.
9. Add a second document dataset and worker-capability sweep.
10. Run the frozen full matrix and generate figures automatically.
11. Draft results and limitations, then rewrite the abstract/introduction around the numbers.
12. Add another task domain only if it materially strengthens the conclusion and is evaluated rigorously.

## My recommended title direction

Keep the current question-led title if verification produces a meaningful conditional result:

> **When Does Verification Matter? A Controlled Study of Local–Cloud LLM Delegation**

If verification is null but the Pareto study is strong:

> **Cloud Thinks, Local Reads? Measuring Cost, Quality, and Exposure in Local–Cloud LLM Delegation**

The question mark is valuable: it signals an empirical study rather than a predetermined systems claim.
