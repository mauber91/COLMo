# COLMo — Initial Fable / Project Context

## Origin idea

A frontier cloud model supervises work but delegates most token volume to a locally hosted model that holds private context (documents, code, PII). The cloud model never sees raw private data — only structured subtask specs and filtered worker outputs. An independent verification loop (schema → evidence → spot-check) gates acceptance, with retry/escalation before synthesis.

## Deployment target (local workers)

Local inference runs on **NVIDIA DGX Spark** (Grace Blackwell, unified memory). Candidate worker models:

| Model | Notes |
|-------|-------|
| **Qwen3-27B** (dense) | Strong reasoning; fits DGX Spark memory budget |
| **Qwen3-35B-A3B** (MoE, ~3B active) | Higher capacity per FLOP; good cost/latency tradeoff |

Serving stack: **vLLM** or **Ollama** with OpenAI-compatible API on the Spark node. Cloud supervisor via OpenAI / Anthropic API.

> The original plan assumed 3–8B on-device models (MinionS regime). DGX Spark enables **27B-class local workers**, which likely narrows the quality gap with frontier models and shifts the paper's emphasis toward **verification in multi-step workflows** and **measured privacy exposure** rather than pure cost arbitrage on tiny models. The hypotheses and ablations below still include smaller-model sweeps for comparability; primary experiments use the Spark deployment above.

---

**COLMo Research Development Plan**

**Executive summary**

The idea is sound, timely, and — in its stated form — already published as MinionS, so the paper must not be framed as "we propose cloud-orchestrated local models." What remains open, and is achievable by one engineer in ~6 weeks, is moving the paradigm from single-shot long-document QA (where MinionS lives) to **multi-step agentic tasks** (codebase QA, tool-using workflows), and making **verification-gated delegation with failure recovery** the measured core mechanism rather than an implementation detail: nobody has published rigorous numbers on how often local workers fail inside agentic pipelines, how well a frontier supervisor catches those failures, what recovery costs, and whether "local" actually beats the obvious alternative of cheap cloud mini-models once you account for everything honestly (including energy, latency, and privacy measured with canaries rather than vibes). The recommended shape is an empirical systems/measurement paper with an open harness: characterize the cost–quality–privacy–latency Pareto frontier of supervisor-orchestrated local execution across three task domains, identify verification as the load-bearing component via ablation, and include the baseline most likely to kill the paper (frontier supervisor + cloud mini workers) yourself before a reviewer does. Realistic outcome: a strong workshop paper (efficient-ML / agents workshop at NeurIPS/ICLR, or EMNLP industry track) with an upgrade path to MLSys if the results are clean.



**1. Problem framing**

**Problem.** Agentic LLM workflows burn most of their cloud tokens on low-difficulty, high-volume subtasks: reading long contexts, searching, extracting, summarizing, reformatting. This is expensive, round-trip-latent, and ships private data (repos, documents, records) to a third party. Local 3–8B models can do many of these subtasks at near-zero marginal cost and zero data egress — but they fail unpredictably, and today's systems either don't use them or trust them blindly.

**Core research question.** *Under what conditions can a frontier cloud model safely delegate subtasks of multi-step agentic workflows to small local models — and how much of the resulting cost/privacy gain survives once you pay for the orchestration, verification, and recovery needed to keep end-task quality at frontier level?*

**Differentiation table** (this is the table reviewers will mentally construct; write it before they do):


|                                                               |                                                                                     |                                                                                                                                                                                             |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Existing paradigm**                                         | **What it does**                                                                    | **COLMo delta**                                                                                                                                                                             |
| MinionS (closest work)                                        | Cloud decomposes single-shot long-doc QA into parallel local chunk-jobs, aggregates | Multi-step *agentic* tasks (tools, state, sequential dependencies); explicit verifier gate with measured catch/recovery rates; heterogeneous local pool + routing; joint privacy accounting |
| PAPILLON                                                      | Local model sanitizes one chat query before cloud call                              | Inverted trust direction (cloud supervises local, not local sanitizing for cloud); multi-step tasks over private corpora, not single-turn chat                                              |
| Model routing (RouteLLM, HybridLLM, FrugalGPT-style cascades) | Pick ONE model per query                                                            | Per-subtask routing *inside* a decomposed plan, with information flow between steps and a supervisor that retries/escalates                                                                 |
| Tool-use agents (ReAct/HuggingGPT lineage)                    | Orchestrator calls tools/models assumed reliable                                    | Delegation targets are *fallible stochastic workers*; the contribution is handling unreliability (verify, retry, escalate), and the objective is resource-driven, not capability-driven     |
| Speculative decoding                                          | Token-level draft/verify inside one decode stream, needs logit access               | Task-level, black-box, semantic verification; no shared tokenizer/distribution required                                                                                                     |
| Mixture-of-Experts                                            | Learned intra-model routing, jointly trained experts                                | System-level routing across independently trained models separated by a network and a privacy boundary                                                                                      |
| Federated learning                                            | Distributed *training* with gradient aggregation                                    | Inference-time division of labor; no training, no gradient exchange                                                                                                                         |
| Split/edge computing                                          | Partition one model's *layers* across device/cloud                                  | Partition the *task* at semantic boundaries across complete heterogeneous models                                                                                                            |


**Strongest thesis (draft).** "In multi-step agentic workflows over private data, a frontier supervisor can delegate the majority of token volume to 3–8B local models while retaining ≥95% of cloud-only task quality — and the enabling mechanism is not routing but *verification-gated delegation*: independent supervisor-side checking with cheap retry/escalation, without which quality collapses."

Note what this thesis does: it makes a falsifiable mechanism claim (testable by ablation), scopes to agentic workflows (where MinionS doesn't operate), and doesn't claim the architecture itself is new.

**2. Possible scientific contributions**


|       |                                                                                                                                                                                                       |                                                 |                                                                                                |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **#** | **Contribution**                                                                                                                                                                                      | **Type**                                        | **Evidence needed**                                                                            |
| C1    | Formalization of task-level delegation for agentic workflows: decompose → route → delegate → verify → {accept, retry-with-feedback, escalate}, with an explicit cost/privacy/latency accounting model | Conceptual (strong if crisp, weak if hand-wavy) | Clean formalism + instantiation; no experiment required, but must be *used* by the experiments |
| C2    | Empirical characterization: cost–quality–privacy Pareto frontiers across 3 agentic domains, multiple local model scales; a data-validated taxonomy of which subtask types delegate safely             | Strong, empirical                               | Full experiment grid (Section 6)                                                               |
| C3    | Mechanism finding: verification is load-bearing — measured catch rate, false-alarm rate, recovery cost; quantifying the "supervisor over-trust" failure                                               | Strong, empirical                               | Ablations + human-audited ground truth labels on delegated outputs                             |
| C4    | The honest control: frontier supervisor + cloud-mini workers vs. local workers, with full accounting (energy, amortized hardware) — settles whether "local" earns its place beyond privacy            | Strong, empirical (and brave)                   | One extra system arm + energy measurement                                                      |
| C5    | Open harness + standardized metrics (canary-based exposure, quality-per-dollar, delegation success) for local-cloud orchestration                                                                     | Engineering                                     | Release-quality code, configs, logs                                                            |


Cut candidate: learned/adaptive routing (C6). It's the most attackable (tiny training data, overfit risk). Keep it as an exploratory ablation, never a headline claim.

**3. Architecture definition**

**Components.**

- **Cloud supervisor** — frontier API model. Owns: task decomposition, subtask spec generation (instruction + schema + acceptance criteria), verification, retry feedback, escalation decisions, final synthesis. Never sees raw private context, only subtask *outputs*.
- **Local model pool** — 1–3 models served locally (e.g., Qwen3-4B/8B, Llama-3.1-8B, a code-tuned 7B; Ollama or MLX on Apple silicon, vLLM on DGX Spark with Qwen3-27B/35B-A3B). Workers are stateless: they receive (subtask spec, context slice), return structured output.
- **Task router** — decides per-subtask: local (which worker) vs. cloud. v0 is a static type-based policy (Section 4); v1 adds per-type empirical success-rate tracking (beta-Bernoulli, escalate-on-fail cascade). Formally: route to the cheapest executor whose estimated failure probability keeps expected total cost — including recovery — below the cloud-direct cost, subject to a hard privacy constraint (raw private content may not route to cloud).
- **Delegation protocol** — typed JSON messages: SubtaskSpec {id, instruction, input_refs, output_schema, acceptance_criteria}, WorkerResult {id, output, evidence_spans, self_report}, Verdict {accept | retry(feedback) | escalate}. Evidence spans (quotes/line refs) are mandatory — they're what makes cheap verification possible.
- **Local execution layer** — tool access lives *only* locally: filesystem, ripgrep/embedding search, document chunking, retrieval index. The cloud can request tool *invocations by name*, never raw content.
- **Verification/critic loop** — supervisor-side checks in increasing cost order: (1) schema validation (free, code), (2) evidence-consistency check (cloud verifies output against the worker-quoted evidence, not the full context), (3) spot-check (re-run a sampled subtask on a second local model or the cloud), then accept/retry/escalate. Verification budget is a tunable knob (verify all vs. sample k%).
- **Privacy boundary** — the machine edge. Everything crossing it is logged verbatim. Raw context never crosses; subtask outputs and evidence spans do (this is precisely where leakage happens, so it's where measurement happens).
- **Cost/latency accounting layer** — per-call JSONL log: {side, model, tokens_in, tokens_out, wall_ms, bytes_crossing_boundary, canaries_detected, energy_j}. This layer *is* contribution C5; build it first.

**Cloud - untrusted for data**

**Local machine - privacy boundary**

SubtaskSpec (no raw data)

WorkerResult + evidence spans

Verdict: accept / retry / escalate

escalation only: minimal excerpt

local route

User task + private corpus

Final answer

Frontier supervisor: plan, verify, synthesize

Task router

Local worker pool (3B-8B models; 27B-class on DGX Spark for primary runs)

Execution layer: fs, search, retrieval

Accounting and leakage log



**Minimal experimentally testable COLMo (v0).** One frontier model + one local model (8B for MinionS-comparable baselines; Qwen3-27B on DGX Spark for primary deployment) + static router + the verify loop + the accounting layer, on one task domain. No pool, no adaptivity, no specialization. Everything else in the paper is an ablation or extension of this object. If v0 can't beat the naive-preprocessing baseline, stop and rethink before building more.

**4. Taxonomy of delegation**


|                                                       |                       |                                                                                                                |                                                   |
| ----------------------------------------------------- | --------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| **Subtask type**                                      | **Local suitability** | **Why**                                                                                                        | **Verification strategy**                         |
| Summarization / context compression                   | High                  | Map-style, parallel, token-heavy — the main savings source                                                     | Evidence spans + sampled spot-checks              |
| Data extraction (structured fields)                   | High                  | Schema-validatable, low ambiguity                                                                              | JSON schema + range/consistency checks (free)     |
| Classification / filtering / relevance judging        | High                  | Short I/O, cheap to sample-audit                                                                               | Sampled re-judging by cloud                       |
| Reranking / retrieval scoring                         | High                  | Errors are soft (rank perturbation, not wrong facts)                                                           | Downstream — did the answer cite retrieved items  |
| Codebase search & navigation                          | High                  | Grep + read + describe; verifiable via returned snippets                                                       | Supervisor checks snippet relevance before use    |
| Memory / note retrieval                               | High                  | Same as retrieval                                                                                              | Same                                              |
| Critique of *local* outputs (prefilter)               | Medium                | Weak critic, but cheap first-pass filter                                                                       | Treat as advisory only, never as accept authority |
| Verification of *cloud* outputs                       | Medium-low            | Only mechanical checks (run tests, check citations exist); semantic verification stays with the stronger model | Restrict to executable/lookup checks              |
| Planning, decomposition, replanning                   | Keep cloud            | The one thing small models reliably botch; errors compound                                                     | —                                                 |
| Final synthesis / user-facing answer                  | Keep cloud            | Quality ceiling lives here                                                                                     | —                                                 |
| Ambiguity resolution, error recovery, novel reasoning | Keep cloud            | Requires the capability gap you're paying for                                                                  | —                                                 |


**Routing policy (proposed, layered).** (0) *Privacy-mandatory*: any subtask whose input contains raw private context routes local, no exception — this is a constraint, not a preference. (1) *Type rule*: table above. (2) *Difficulty gate*: within delegable types, route to cloud if input ambiguity is high (proxy: subtask spec requires >N constraints, or worker self-reports low confidence — but never *accept* on self-report alone; recent work on multi-agent delegation protocols finds self-reported quality is anti-correlated with actual quality when workers are miscalibrated, which 3B models are). (3) *Feedback*: maintain per-(type, worker) empirical acceptance rates from the verifier; demote types whose acceptance falls below threshold. (4) *Cascade on failure*: retry locally with verifier feedback once, then escalate the single subtask (not the whole task) to cloud with a minimal excerpt.

**5. Hypotheses**

All numeric values are pre-registered targets, not results.


|               |                                                                                                                                                           |                                                         |                                                                                                              |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| **ID**        | **Hypothesis**                                                                                                                                            | **Primary metric**                                      | **Falsified if**                                                                                             |
| H1            | COLMo reduces cloud tokens ≥5x (input-dominated) on context-heavy agentic tasks at ≤5 pt quality drop vs. cloud-only                                      | Cloud tokens; task accuracy                             | Reduction <3x, or quality drop >5 pts at any reduction level                                                 |
| H2            | Verification is load-bearing: removing the verifier increases end-task error ≥2x on delegation-heavy tasks; verifier catch rate ≥70% at ≤15% false alarms | Catch rate vs. human-audited labels; end accuracy delta | No-verifier variant matches full COLMo (then routing, not verification, carries the system — rewrite thesis) |
| H3            | Latency is competitive but not better: p50 end-to-end ≤1.5x cloud-only; parallel local fan-out wins only on long-context map steps                        | Wall-clock p50/p95, phase breakdown                     | p50 >2x cloud-only across domains                                                                            |
| H4            | Privacy exposure drops ≥90%: canary leakage rate and raw-context bytes crossing the boundary fall by an order of magnitude vs. cloud-only                 | Canary leakage rate; boundary bytes                     | Canaries leak through worker summaries at >25% of cloud-only rate                                            |
| H5            | There is a local-capability knee near 3–4B: below it, retry/escalation overhead erodes ≥50% of token savings                                              | Savings vs. model size curve                            | Savings are monotone and knee-free down to 1B (delegation is easier than assumed)                            |
| H6            | Supervisor recovery (retry-with-feedback, then escalate) repairs ≥50% of delegated-step failures at ≤20% extra cloud tokens                               | Recovery rate; marginal tokens                          | Retries mostly fail and escalations dominate (delegation was mis-scoped)                                     |
| H7 (optional) | A task-matched pool (code-tuned + general worker) beats a single generalist at equal local budget by ≥5 pts on code tasks                                 | Domain accuracy                                         | No pool advantage (simplifies the system — fine outcome)                                                     |


**6. Experimental design**

Common setup: one frontier API model (pick one flagship; pin the snapshot ID), its mini/flash tier for the control arm, local models Qwen3-4B/8B + Llama-3.1-8B (+ one code-tuned 7B for H7) at pinned quantization for ablation sweeps; primary local worker Qwen3-27B or Qwen3-35B-A3B on DGX Spark via vLLM, N ≈ 100–150 instances per domain, 3 repeated runs on a 30-instance subset for variance, hard API spend caps, every call cached to disk. Rough cloud budget: $300–800 total; confirm with Week 2 pilot before full runs.

**Domain A — Codebase QA (the distinctive one; MinionS never touched agentic code tasks).**

- Dataset: RepoQA and/or SWE-bench Lite *file-localization* subtask (predicted relevant files vs. gold patch files — programmatically scoreable; skip full repair, it's out of budget). Verify current benchmark versions in Week 1.
- Task: answer questions about a real repo / localize the files relevant to an issue, requiring multi-file exploration.
- COLMo variant: supervisor plans search queries; local workers run search, read files, return summaries + evidence snippets; supervisor verifies snippets support claims, then answers.
- Metrics: accuracy / file-recall@k, cloud tokens, cost, latency, delegation acceptance rate, catch rate.
- Expected if thesis holds: large input-token savings (repos are huge), quality within a few points, verifier catches "confidently wrong file" errors.
- Failure cases to instrument: local worker misses the relevant file and reports "not found" (silent recall failure — verifier can't catch what was never surfaced; mitigate with overlapping shard assignments); worker summarizes code it didn't actually read.

**Domain B — Document QA over private corpora (deliberate overlap with MinionS for comparability + the privacy testbed).**

- Dataset: QASPER or FinanceBench (both used by MinionS — overlap is intentional so MinionS-style protocol can be run as a baseline on identical data), plus a canary-injection pipeline: plant K unique synthetic PII strings (fake names, IDs, emails) per document set.
- Task: multi-question QA over document collections.
- COLMo variant: standard decompose/delegate/verify; canaries measure what leaks through worker outputs into cloud-bound payloads.
- Metrics: answer F1/accuracy, all cost metrics, canary leakage rate, PII-token rate (Presidio) on boundary traffic.
- Expected: quality parity with MinionS-style baseline; *lower leakage* if the delegation protocol instructs redaction and verification includes a leakage check — this is a measurable delta over MinionS, which doesn't measure leakage-through-summaries at all.
- Failure cases: canaries embedded in the exact answer span (irreducible leakage — report as such); aggressive redaction destroying answer quality (measure the trade-off curve).

**Domain C — Multi-step workflow / tool-use tasks.**

- Dataset: WorkBench (office tasks with mock tools and deterministic outcome checks) or τ-bench-style tool-use tasks; fall back to MuSiQue multi-hop QA with local retrieval if harness integration exceeds 3 days (MuSiQue also overlaps MinionS, which is acceptable but weaker for the agentic story).
- Task: multi-step tool-mediated goals where step t depends on step t-1 — the setting where error compounding makes verification matter most.
- COLMo variant: supervisor plans; local workers execute tool calls and intermediate transformations; verifier gates each step's output before it feeds the next.
- Metrics: task success rate (deterministic checks), steps-to-completion, all cost metrics, recovery rate after mid-pipeline failure.
- Expected: this is where no-verifier ablation should collapse hardest (compounding); COLMo's savings smaller than Domain A/B (less raw context to offload) — report honestly.
- Failure cases: cascade failures the verifier catches too late (step 3 wrong because step 1 subtly wrong yet plausible); orchestration token overhead exceeding savings on short tasks (measure the break-even task length).

**7. Baselines**


|                                                                                                      |                                                      |                                                                                                                                                                                                                                                                       |
| ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Baseline**                                                                                         | **What it isolates**                                 | **Why non-negotiable**                                                                                                                                                                                                                                                |
| Cloud-only frontier agent (same scaffold, no delegation)                                             | Quality ceiling, cost ceiling                        | The reference point for "quality retained"                                                                                                                                                                                                                            |
| Local-only 8B (same scaffold)                                                                        | Quality floor; is orchestration even needed          | Cheap to run, expected to lose on quality                                                                                                                                                                                                                             |
| Naive preprocess: local summarizes everything once → cloud answers (no supervision, no verification) | Does *orchestration* beat a dumb pipeline            | If COLMo can't beat this, the paper has no system contribution                                                                                                                                                                                                        |
| Fixed per-query router (RouteLLM-style: whole query → local or cloud)                                | Decomposition+supervision vs. plain model selection  | Separates COLMo from the routing literature                                                                                                                                                                                                                           |
| MinionS-style protocol (their open-source implementation, same models/data)                          | The published state of the art in this exact space   | Reviewers will demand it; running it yourself on Domain B is the credibility move                                                                                                                                                                                     |
| Retrieval-only RAG (embeddings + cloud, no local LLM)                                                | Do local LLMs add value beyond retrieval             | Especially for Domains A/B                                                                                                                                                                                                                                            |
| **Frontier supervisor + cloud-mini workers** (same protocol, workers = flash/mini tier)              | Is the benefit from *hierarchy* or from *local-ness* | **The baseline most likely to kill the paper.** Mini-tier cloud models are cheap, fast, and good. If they Pareto-dominate on cost-quality, then privacy and offline capability are COLMo's only surviving axes — you need to know this in Week 3, not from Reviewer 2 |


**8. Metrics**


|                             |                                                                                                                                                                                                                                       |                                                                                              |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **Metric**                  | **Definition / measurement**                                                                                                                                                                                                          | **Gotchas**                                                                                  |
| Task quality                | Domain-native: accuracy, F1, file-recall@k, deterministic task success. LLM-judge only where unavoidable — different model family than the supervisor + human audit on a 50-item subsample                                            | Judge circularity (frontier grading its own orchestration) is a known reviewer attack        |
| Cloud input / output tokens | From API usage fields, logged per call                                                                                                                                                                                                | Separate them: savings are input-dominated; output tokens (plans, verifications) may *rise*  |
| Local tokens                | From local runtime counters                                                                                                                                                                                                           | Report prefill vs. decode; prefill dominates on chunk-reading                                |
| Total cost                  | Cloud: tokens x pinned prices. Local: report three columns — marginal ($0), energy-based (powermetrics/nvidia-smi x $/kWh), amortized hardware ($/1k tokens estimate)                                                                 | "Local is free" is a sleight-of-hand reviewers will punish; publishing all three preempts it |
| Latency                     | Wall-clock e2e p50/p95 + phase breakdown (plan / local exec / verify / synthesize)                                                                                                                                                    | Local prefill on consumer hardware is slow; don't cherry-pick                                |
| Privacy exposure            | (a) Canary leakage rate: fraction of planted canaries appearing in any cloud-bound payload (normalized match); (b) PII-token rate via Presidio on boundary traffic; (c) raw-context transmission ratio (bytes crossed / corpus bytes) | Never say "privacy-preserving" — no formal guarantee; say "exposure reduction"               |
| Local compute               | Tokens/s, utilization, peak memory, joules per task                                                                                                                                                                                   | Thermal throttling on laptops corrupts latency runs — pin power mode, log temperature        |
| Delegation success rate     | Fraction of delegated subtasks accepted by verifier on first attempt                                                                                                                                                                  | Per subtask-type — this validates the Section 4 taxonomy empirically                         |
| Verification catch rate     | P(flag | output actually wrong), P(flag | correct), against ~150 human-audited delegated outputs (stratified sample; the engineer labels them)                                                                                        | Without human ground truth this metric is circular; budget the labeling time                 |
| Quality-per-dollar          | Report the full cost-quality Pareto curve; QpD scalar only as secondary                                                                                                                                                               | A single scalar invites threshold gaming                                                     |


**9. Ablation studies**


|                                                                      |                                                                                  |
| -------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| **Ablation**                                                         | **Question answered**                                                            |
| No verifier (accept all local outputs)                               | Is verification load-bearing? (H2 — the paper's centerpiece)                     |
| Verification budget sweep (verify 100% / 50% / 25% / schema-only)    | Cheapest verification that preserves quality                                     |
| No router (delegate everything delegable, no difficulty gate)        | Does routing add anything beyond the type taxonomy                               |
| Static vs. feedback-adaptive routing                                 | Is adaptivity worth its complexity (exploratory, not headline)                   |
| Local model size sweep: 1.5B / 4B / 8B / 14B / 27B                   | Locate the capability knee (H5)                                                  |
| Single generalist vs. specialized pool                               | H7; if null, simplify the architecture and say so                                |
| Supervisor involvement: plan-once-verify-final vs. verify-every-step | Where supervision dollars matter; interacts with domain (C should need per-step) |
| No retry (fail → immediate escalation)                               | Value of retry-with-feedback vs. its token cost (H6)                             |


**10. Failure modes and risks**

- **Local hallucination with plausible surface form** — the dangerous case; evidence-span requirements + consistency checks target exactly this. Measure: hallucination rate among *accepted* outputs (from the human audit).
- **Silent recall failure** — worker says "nothing found" and the verifier has nothing to check. Mitigate with overlapping shard assignment; measure recall against gold.
- **Supervisor over-trust** — verifier rubber-stamps fluent outputs. The false-negative side of catch rate; report it, don't hide it.
- **Verification failure on compounding chains** (Domain C) — early subtle error validated locally, poisons later steps. Instrument step-level provenance so post-hoc analysis can localize the first wrong step.
- **Privacy leakage through summaries** — the canary pipeline exists precisely because "we didn't send the document" is not the same as "nothing leaked."
- **Orchestration latency overhead** — every delegation adds a cloud round trip; expect COLMo to *lose* latency on short tasks and report the break-even context length.
- **Cost shifting, not cost saving** — local compute isn't free (energy, hardware, user time when slow); the three-column cost accounting addresses this head-on.
- **Prompt injection via local content** — local workers read untrusted documents and their outputs feed the supervisor; a malicious document could steer the whole system. At minimum a paragraph in limitations; a cheap 20-example injection probe would be a nice security sidebar. Local tool access (filesystem) must be read-only in all experiments.
- **Reproducibility drift** — pin API snapshots, quantization levels (Q4 vs FP16 changes everything), seeds, prompt versions; cache all responses.

**11. Related work map**

No invented citations; anchors listed are ones verified during this session's searches or long-established. Verify everything in Week 1.


|                                                 |                                                                                                                     |                                                                                                                                                                                                                                                                                                      |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Area**                                        | **Search queries**                                                                                                  | **Verified/likely anchors**                                                                                                                                                                                                                                                                          |
| Local-cloud LLM collaboration (closest)         | "on-device cloud LLM collaboration protocol", "MinionS decompose execute aggregate", "LLM SLM collaboration survey" | MinionS (arXiv 2502.15964, ICML 2025); Secure Minions (Hazy Research blog 2025); surveys arXiv 2507.16731, 2505.07460; an ICML 2026 paper "Bridging On-Device and Cloud LLMs for Collaborative Reasoning" (Fang et al.) surfaced in citations — read it carefully, it may overlap your routing story |
| Privacy delegation                              | "privacy-conscious delegation local LLM", "PII leakage LLM prompt sanitization"                                     | PAPILLON + PUPA benchmark (NAACL 2025, arXiv 2410.17127); Apple Private Cloud Compute white paper (production analog)                                                                                                                                                                                |
| Model routing / cascades / cost-aware inference | "LLM router cost quality tradeoff", "LLM cascade weak strong escalation", "FrugalGPT"                               | RouteLLM (LMSYS 2024); Hybrid LLM (ICLR 2024); FrugalGPT (2023); AutoMix (2023–24)                                                                                                                                                                                                                   |
| LLM agents & hierarchical orchestration         | "hierarchical LLM agent planner executor", "orchestrator worker LLM multi-agent"                                    | HuggingGPT, ReAct, AutoGen, MetaGPT (2023–24); plan-and-execute agent literature                                                                                                                                                                                                                     |
| SLM agent economics                             | "small language models agentic AI position"                                                                         | NVIDIA position paper (arXiv 2506.02153) — your motivation section in a can                                                                                                                                                                                                                          |
| Verifiers / critics                             | "LLM verifier critic self-correction limits", "LLM-as-judge reliability", "process reward model"                    | GSM8K verifiers (Cobbe 2021); LLM-as-judge (Zheng 2023); CriticGPT (2024); recent work showing self-reported worker confidence is untrustworthy for routing (2026 preprints on delegation protocols — verify before citing)                                                                          |
| Speculative decoding                            | "speculative decoding draft verify", "token-level vs task-level speculation"                                        | Leviathan 2023; Chen 2023 — cite to *contrast* granularity, one paragraph                                                                                                                                                                                                                            |
| MoE                                             | "mixture of experts routing sparse LLM"                                                                             | Shazeer 2017; Switch Transformer — contrast intra- vs inter-model routing, one paragraph                                                                                                                                                                                                             |
| Federated learning                              | "federated learning LLM survey"                                                                                     | FedAvg (McMahan 2017) — one contrast sentence; don't over-review                                                                                                                                                                                                                                     |
| Edge AI / split computing                       | "split computing LLM device edge cloud", "collaborative edge inference LLM"                                         | Network-edge inference surveys (2025–26, found above)                                                                                                                                                                                                                                                |
| RAG                                             | "retrieval augmented generation baseline long document QA"                                                          | Lewis 2020; Self-RAG; RAPTOR                                                                                                                                                                                                                                                                         |
| Anytime/early-exit inference                    | "early exit inference anytime prediction neural"                                                                    | BranchyNet lineage — brief contrast only                                                                                                                                                                                                                                                             |


**12. Paper positioning**

Recommended: **empirical agent-systems paper** — "a measurement study of verifier-gated delegation from frontier to local models in agentic workflows," with the system as instrument rather than hero. Why this framing wins over the alternatives: a pure *architecture* paper loses novelty to MinionS/HuggingGPT; a pure *edge-AI* paper mispositions you into a community expecting network/hardware contributions; a pure *privacy* paper invites formal-guarantee expectations you can't meet; a pure *systems* (MLSys/EuroSys) paper expects throughput/serving engineering depth that isn't the point. The empirical framing converts your biggest weakness (the architecture exists) into a strength (nobody has measured it properly in agentic settings, with honest baselines and privacy instrumentation).

Venue ladder: (1) workshop first — an efficient-foundation-model-systems or agents workshop at NeurIPS/ICLR (ES-FoMo-style); (2) if results are strong and the harness is solid, EMNLP industry/findings track or MLSys as the archival target. Given 6 weeks and one engineer, plan for the workshop paper and let the archival version be the stretch goal.

**13. Paper outline**

1. **Abstract** — must state: setting (agentic tasks over private local data), mechanism (verifier-gated delegation), headline numbers (token reduction @ quality retention, catch rate, exposure reduction), and the honest control result (vs. cloud-mini workers).
2. **Introduction** — must establish: token burn in agentic workflows is input-dominated and delegable; naive delegation fails (forward-reference the no-verifier ablation as motivation); contributions C1–C5. The MinionS delta must appear *in the intro*, not buried in related work.
3. **Related work** — must show: you know MinionS/PAPILLON/routing cold and can state your delta in one sentence each. Table-form comparison recommended.
4. **COLMo architecture** — must define: the protocol formally (message types, verification decision rule, routing policy, privacy constraint), so someone could reimplement from the paper alone.
5. **Implementation** — must specify: models, quantization, serving stack, prompt versions, the accounting layer; enough for reproduction; point to the release.
6. **Experiments** — must justify: domain choice (why these three stress different delegation properties), baselines (especially why cloud-mini workers is included), metrics (especially canaries and human-audited catch rates).
7. **Results** — must show: the Pareto plots (cost vs. quality per domain, COLMo variants and all baselines on the same axes); the per-subtask-type delegation success table (validating Section 4's taxonomy with data); the privacy table.
8. **Ablations** — must prove the thesis: no-verifier collapse, verification-budget curve, model-size knee, retry value.
9. **Limitations** — must concede: no formal privacy guarantee; prompt-injection surface; 2–3 domains at N≈150; consumer-hardware latency; results contingent on current API pricing.
10. **Conclusion** — one paragraph; restate the mechanism finding, not the system.

**14. Minimum viable paper (credible workshop submission)**

- **Scope:** Domain B only (document QA + canaries), one local model (8B for MinionS parity; Qwen3-27B on DGX Spark for primary runs), COLMo v0.
- **Systems:** COLMo v0, cloud-only, local-only, naive-preprocess, MinionS-style protocol. (Cloud-mini workers strongly recommended even here; it's one config change.)
- **Ablations:** no-verifier, plus verification-budget sweep if time allows.
- **Metrics:** quality, cloud tokens in/out, three-column cost, canary leakage, latency, catch rate against ~100 hand-labeled delegations.
- **Claims (all falsifiable, none about "a new architecture"):** (1) verifier-gated delegation retains ≥X% of cloud-only quality at Y-fold token reduction in a setting where the no-verifier variant loses Z points; (2) verification catch rate is A% at B% false alarms and costs C% extra tokens; (3) leakage-through-summaries is measurable and reducible.
- **Effort estimate:** ~3 weeks of the roadmap below; the remaining weeks upgrade it toward the full paper.

**15. Implementation roadmap (6 weeks)**

- **Week 1 — Literature and framing.** Run Section 11 queries; read MinionS, PAPILLON, and the two surveys end-to-end; write the one-sentence-delta table; pick final benchmarks and verify licenses/availability; write the pre-registration doc (hypotheses + targets from Section 5, frozen). Engineering: repo skeleton, uv-managed Python project, provider adapters (one cloud API + Ollama/MLX/vLLM on DGX Spark), the JSONL accounting logger, response cache (SQLite), config-versioned prompts.
- **Week 2 — Prototype.** Implement the delegation protocol (SubtaskSpec/WorkerResult/Verdict), COLMo v0 loop, static router, verifier (schema → evidence-consistency → spot-check); implement cloud-only / local-only / naive-preprocess baselines under the same scaffold; canary-injection pipeline; 20-example pilot on Domain B; freeze prompts; project full-run costs from pilot telemetry.
- **Week 3 — Experiments.** Full Domain B runs (all systems incl. MinionS-style and cloud-mini workers); Domain A harness + runs; start Domain C harness. Repeated-subset runs for variance. Nightly: check spend against caps.
- **Week 4 — Ablations + audit.** No-verifier, verification-budget sweep, model-size sweep (pull 1.5B/4B/14B/27B), no-retry; Domain C runs; hand-label ~150 delegated outputs for catch-rate ground truth (budget two full days — it's tedious and essential).
- **Week 5 — Analysis.** Pareto plots, per-type delegation success table, error taxonomy from failure traces, break-even analysis (context length where COLMo wins), decide which hypotheses survived; kill any claim the data doesn't support; write the results section first.
- **Week 6 — Draft.** Full draft, figures, reproducibility package (configs, cached traces, harness); self-review against Section 16's attack list; external read from one colleague if available.

**16. Critical review (harsh, as requested)**

- **The idea, as pitched, is not novel — and the pitch text proves the risk.** "Cloud model plans/routes/verifies, local models execute, to save tokens and preserve privacy" is MinionS's abstract plus a router. If your intro could double as a MinionS summary, the paper is dead on arrival. Every claim must be scoped to what MinionS didn't do: agentic multi-step tasks, measured verification, honest controls, leakage measurement.
- **The cloud-mini-worker baseline may beat you on cost-quality.** Flash/mini-tier models are extremely cheap and better than 8B local models. There is a real chance COLMo's only surviving advantages are privacy and offline operation. Plan for this outcome: it's still a publishable finding *if* your privacy measurement is rigorous — which is why canaries are existential infrastructure, not a nice-to-have.
- **Drop "swarm."** You will run one to three local models. "Swarm" invites ridicule and signals product marketing, not research.
- **Do not claim latency wins.** Consumer-hardware prefill over long chunks is slow; orchestration adds round trips. Expect to lose latency on most tasks and report where the crossover lies. A conditional, honest latency story is credible; a cherry-picked one is a rejection.
- **"Local is free" will be attacked.** Three-column cost accounting (marginal / energy / amortized) in every table.
- **Judge circularity.** If the supervisor's model family also grades quality, your quality numbers are suspect. Prefer programmatically scoreable benchmarks; where a judge is unavoidable, different family + human audit subsample.
- **Verification catch rate without human labels is circular.** The 150-label audit is the difference between a measured mechanism and a vibe.
- **Too-broad claims to avoid:** "privacy-preserving" (no formal guarantee — say "exposure reduction"), "generalizes to agentic AI" (you tested 3 domains at N≈150), "learned routing" as a headline (trained on crumbs), any claim about models/prices beyond your pinned snapshots.
- **What makes it look like research, not a product pitch:** pre-registered hypotheses with falsification criteria; the strongest baseline included voluntarily; ablations that could have killed the thesis; failure analysis with the same care as success analysis; released harness and traces. What makes it look like a product: architecture diagrams with more boxes than experiments, capability language ("enables", "unlocks"), and no baseline that could win.

**17. Naming check**

"COLMo — Cloud-Orchestrated Local Models" has one material problem and one cosmetic one. Material: it reads as a sibling of AI2's **OLMo** (and Molmo) model families — reviewers will parse "COLMo" as "a language model someone trained," but your artifact is a protocol/system, not a model. Cosmetic: "Cloud-Orchestrated Local Models" is accurate and fine. Because the collision genuinely misleads, alternatives are warranted:


|                                                    |                                                                                                                                                                                        |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Name**                                           | **Rationale**                                                                                                                                                                          |
| Delegate-and-Verify (mechanism title, no codename) | Strongest scientifically; names the contribution, not the brand. Usable as: "Delegate and Verify: Frontier-Supervised Local Execution for Agentic Workflows"                           |
| FOREMAN                                            | A foreman supervises workers on-site — exactly the trust relationship; memorable; note a name collision with the Foreman infrastructure tool (different community, probably tolerable) |
| DISPATCH                                           | Supervisor dispatches subtasks; neutral, systems-flavored                                                                                                                              |
| COLMENA (Spanish: beehive)                         | Keeps your phonetics and the worker-pool metaphor without the -LMo suffix; check for collisions with existing HPC agent frameworks before committing                                   |
| CONDUCTOR                                          | Clean orchestration metaphor; slightly generic and collides with Netflix Conductor                                                                                                     |


Recommendation: mechanism-descriptive title, optional codename second. Don't spend more than an hour on this.



**Strongest recommended thesis and first experiments**

**Thesis.** *In multi-step agentic workflows over private local data, verification-gated delegation lets a frontier supervisor offload the large majority of token volume to 3–8B local models while retaining ≥95% of cloud-only task quality; independent supervisor-side verification with cheap retry/escalation is the load-bearing mechanism — without it quality collapses — and the privacy benefit (order-of-magnitude reduction in measured data exposure) is what distinguishes local workers from equally cheap cloud mini-models.*

**Minimum first experiment set (run these before building anything else):**

1. Domain B pilot, N=20: cloud-only vs. local-only vs. naive-preprocess vs. COLMo v0 — confirms the harness, the accounting layer, and that COLMo v0 beats naive-preprocess at all.
2. Same pilot with the verifier disabled — if quality doesn't drop, the thesis is wrong and you need to know in Week 2.
3. Same pilot with cloud-mini workers — if it Pareto-dominates, pivot the paper's center of gravity to privacy immediately.
4. Canary smoke test — plant 20 canaries, confirm the leakage detector catches them in boundary traffic.
