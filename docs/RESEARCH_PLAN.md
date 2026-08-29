# COLMo Research Development Plan

## Executive summary

COLMo (Cloud-Orchestrated Local Models) is an empirical study of **verifier-gated delegation**: a frontier cloud model plans, routes, verifies, and synthesizes while 3–8B local models execute token-heavy subtasks over private data. The naive architecture is already published as MinionS (ICML 2025); this project must therefore **not** claim novelty on decomposition alone. The defensible thesis is that verification with retry/escalation is the load-bearing mechanism for preserving quality while cutting cloud tokens—and that measured privacy-exposure reduction distinguishes local workers from equally cheap cloud mini-models. This document is the full research plan: problem framing, architecture, hypotheses, experiments, baselines, metrics, ablations, risks, related work, paper outline, MVP scope, roadmap, and critical review. Current harness status and diagnostic results are noted where they constrain claims.

---

## 1. Problem framing

### What problem does COLMo solve?

Agentic LLM workflows spend most cloud tokens on low-difficulty, high-volume work: reading long contexts, searching, extracting, summarizing, and reformatting. This is expensive, latency-sensitive, and ships private data to third parties. Local 3–8B models can perform many of these subtasks at near-zero marginal API cost and zero raw-data egress—but they fail unpredictably, and systems either ignore them or trust them blindly.

### Core research question

**Under what conditions can a frontier cloud model safely delegate subtasks of multi-step agentic workflows to small local models—and how much of the resulting cost/privacy gain survives once orchestration, verification, and recovery overhead are paid honestly?**

### Differentiation from adjacent work

| Paradigm | What it does | COLMo delta |
|---|---|---|
| **MinionS** (Narayan et al., 2025) | Cloud decomposes long-doc QA; local executes chunk jobs; cloud aggregates | Multi-step **agentic** tasks; explicit verifier gate with measured catch/recovery; heterogeneous local pool; joint privacy accounting |
| **PAPILLON** (Li et al., 2025) | Local sanitizes chat queries before cloud call | Cloud **supervises** local workers; multi-step tasks over private corpora |
| **Model routing** (RouteLLM, HybridLLM, FrugalGPT) | Pick one model per query | Per-**subtask** routing inside a decomposed plan with retry/escalation |
| **Tool-use agents** (ReAct, HuggingGPT) | Orchestrator calls reliable tools | Delegation targets are **fallible stochastic workers**; objective is resource-driven |
| **Speculative decoding** | Token-level draft/verify inside one decode stream | Task-level, black-box, semantic verification |
| **Mixture-of-Experts** | Learned intra-model routing | System-level routing across independently trained models |
| **Federated learning** | Distributed training | Inference-time division of labor; no gradient exchange |
| **Split/edge computing** | Partition model layers across tiers | Partition the **task** at semantic boundaries |

### Strongest thesis

In multi-step agentic workflows over private data, a frontier supervisor can delegate the majority of token volume to 3–8B local models while retaining ≥95% of cloud-only task quality—and the enabling mechanism is **verification-gated delegation** (independent supervisor-side checking with cheap retry/escalation), without which quality collapses.

---

## 2. Possible scientific contributions

| # | Contribution | Type | Evidence |
|---|---|---|---|
| C1 | Formal task-level delegation protocol (decompose → route → delegate → verify → accept/retry/escalate) with cost/privacy/latency accounting | Conceptual (strong if used by experiments) | Formalism + open harness |
| C2 | Empirical Pareto frontiers across code QA, doc QA, tool workflows | **Strong empirical** | Full experiment grid |
| C3 | Mechanism: verification is load-bearing; catch rate, false alarms, recovery cost | **Strong empirical** | Ablations + human-audited labels |
| C4 | Honest control: frontier supervisor + cloud-mini workers vs local workers | **Strong empirical** | Extra system arm + energy accounting |
| C5 | Open harness + standardized metrics (canary exposure, quality-per-dollar) | Engineering | Released code and traces |

**Cut from headline claims:** learned/adaptive routing (exploratory ablation only).

---

## 3. Architecture definition

### Components

| Component | Role |
|---|---|
| **Cloud supervisor** | Decomposition, subtask specs, verification, retry feedback, escalation, final synthesis. Never sees raw private context—only subtask outputs. |
| **Local model pool** | 1–3 stateless workers (3–8B). Receive (subtask spec, context slice); return structured output + evidence spans. |
| **Task router** | Static type-based policy (v0); optional adaptive routing from verifier acceptance rates (v1). |
| **Delegation protocol** | Typed messages: `SubtaskSpec`, `WorkerResult`, `Verdict {accept \| retry \| escalate}`. |
| **Local execution layer** | Read-only tools: filesystem, search, retrieval. Cloud requests tool invocations by name, not raw content. |
| **Verification/critic loop** | Schema → evidence-consistency → spot-check → accept/retry/escalate. |
| **Privacy boundary** | Machine edge. All cloud-bound payloads logged; raw context never crosses. |
| **Cost/latency accounting** | Per-call JSONL: tokens, cost, latency, boundary bytes, canaries detected. |

### Architecture diagram (text)

```text
User task + private corpus
  → Cloud supervisor (plan; no source text)
  → Task router (local vs cloud per subtask)
  → Local workers + tools (extract/summarize over chunks)
  → Verifier (cloud checks outputs + evidence spans)
  → {accept | retry-with-feedback | escalate single subtask}
  → Cloud synthesis (validated findings only)
  → Final answer + accounting log
```

### Minimal experimentally testable COLMo (v0)

One frontier model + one local 8B + static router + verify loop + accounting layer, on one task domain (Domain B doc-QA). No pool, no adaptivity. Implementation: `colmo/systems/colmo_v0.py`, `configs/experiments/v0-domain-b-pilot.yaml`.

---

## 4. Taxonomy of delegation

| Subtask type | Local? | Verification |
|---|---|---|
| Summarization, extraction, classification, reranking, codebase search, memory retrieval | **High** | Schema + evidence spans + spot-check |
| Critique of local outputs (prefilter) | Medium | Advisory only |
| Planning, decomposition, replanning | **Cloud** | — |
| Final synthesis, ambiguity resolution, novel reasoning | **Cloud** | — |

**Routing policy (layered):**

1. Privacy-mandatory: raw private context → local only.
2. Type rule: table above.
3. Difficulty gate: escalate ambiguous subtasks (never accept on self-report alone).
4. Feedback: demote (type, worker) pairs with low verifier acceptance.
5. Cascade: retry locally once → escalate single subtask to cloud with minimal excerpt.

---

## 5. Hypotheses

Pre-registered in [`PRE_REGISTRATION.md`](PRE_REGISTRATION.md):

| ID | Hypothesis | Falsification |
|---|---|---|
| H1 | ≥95% cloud-only F1 retained (Domain B, N=150) | COLMo F1 < 90% of cloud-only |
| H2 | ≥3× cloud token reduction | Reduction < 2× |
| H3 | No-verifier drops F1 ≥5 pp OR wastes 2× cloud tokens | Within 2 pp of full COLMo |
| H4 | Local workers leak fewer canaries than cloud-mini at matched quality | Leakage diff < 2 pp |
| H5 | Verifier catch rate ≥60% on hand-labeled bad delegations | Catch rate < 40% |

Additional exploratory hypotheses (H6 recovery rate, H7 specialized pool) in pre-registration amendments.

---

## 6. Experimental design

### Domain A — Codebase QA

- **Dataset:** RepoQA or SWE-bench Lite file-localization subtask.
- **COLMo:** Supervisor plans search; local workers grep/read; verifier checks snippet relevance.
- **Expected:** Large input-token savings; verifier catches wrong-file errors.
- **Failure cases:** Silent recall failure; summarizing unread code.

### Domain B — Document QA (pilot domain)

- **Dataset:** QASPER / FinanceBench + canary injection.
- **COLMo:** Decompose/delegate/verify; measure leakage-through-summaries.
- **Pilot:** N=20 (`configs/experiments/v0-domain-b-pilot.yaml`); full N=150.
- **Failure cases:** Canaries in answer span; over-redaction destroying quality.

### Domain C — Multi-step tool workflows

- **Dataset:** WorkBench or τ-bench-style tasks.
- **COLMo:** Per-step verification before chaining.
- **Expected:** No-verifier ablation collapses hardest here.
- **Failure cases:** Compounding subtle errors; orchestration overhead on short tasks.

Each experiment specifies: dataset, task, baselines, COLMo variant, metrics, expected result, failure cases (see Section 7–8).

---

## 7. Baselines

| Baseline | Purpose |
|---|---|
| Cloud-only frontier | Quality/cost ceiling |
| Local-only 8B | Quality floor |
| Naive preprocess (local summarize → cloud answer) | Does orchestration beat dumb pipeline? |
| Fixed per-query router | vs decomposition+supervision |
| MinionS-style protocol | Published SOTA in this space |
| Retrieval-only RAG | Local LLM value beyond retrieval |
| **Cloud-mini workers** | Killer control: hierarchy vs local-ness |

All implemented under `colmo/systems/baselines/` and `colmo/runner.py`.

---

## 8. Metrics

| Metric | Definition |
|---|---|
| Task quality | F1, EM (multi-gold); deterministic checks for tool tasks |
| Cloud/local tokens | Input, output, cached—logged per call |
| Total cost | Cloud token pricing + local GPU-hour scenarios (marginal / energy / amortized) |
| Latency | Wall-clock p50/p95 + phase breakdown |
| Privacy exposure | Canary leakage rate; PII-token rate (Presidio); raw-context transmission ratio |
| Delegation success | Verifier first-pass acceptance rate, by subtask type |
| Verification catch rate | P(flag \| wrong) vs human labels |
| Quality-per-dollar | Pareto curves primary; scalar secondary |

See [`metrics.md`](metrics.md) and [`cost_model.md`](cost_model.md).

---

## 9. Ablation studies

| Ablation | Question |
|---|---|
| No verifier | Is verification load-bearing? (H3) |
| Verification budget sweep | Cheapest verification preserving quality |
| No router | Does routing add beyond type taxonomy |
| Static vs adaptive routing | Exploratory |
| Local model size sweep (1.5B–14B) | Capability knee (H5) |
| Single vs specialized pool | H7 |
| Supervisor: plan-once vs verify-every-step | Where supervision dollars matter |
| No retry (immediate escalation) | Value of retry-with-feedback (H6) |

---

## 10. Failure modes and risks

- Local hallucination with plausible form → evidence-span requirements
- Silent recall failure → overlapping shard assignment
- Supervisor over-trust → measure false-negative catch rate
- Privacy leakage through summaries → canary pipeline
- Orchestration latency overhead → report break-even context length
- Cost shifting to local compute → three-column cost accounting
- Prompt injection via local content → limitations + optional injection probe
- Reproducibility drift → pin API snapshots, quantization, prompts

---

## 11. Related work map

See [`RELATED_WORK.md`](RELATED_WORK.md) for the delta table and literature search queries. Key anchors: MinionS (2502.15964), PAPILLON (NAACL 2025), edge-SLM/cloud-LLM surveys (2507.16731, 2505.07460), RouteLLM, HybridLLM, FrugalGPT.

---

## 12. Paper positioning

**Recommended:** Empirical agent-systems / measurement paper—not pure architecture (MinionS exists), not pure edge-AI (no hardware contribution), not pure privacy (no formal guarantee).

**Venue ladder:** Workshop (efficient-ML/agents) → EMNLP industry/findings or MLSys if results strong.

---

## 13. Paper outline

1. **Abstract** — setting, mechanism, headline numbers, honest control result.
2. **Introduction** — token burn; naive delegation fails; contributions; MinionS delta in intro.
3. **Related work** — one-sentence deltas.
4. **COLMo architecture** — formal protocol reproducible from paper.
5. **Implementation** — models, stack, prompts, accounting.
6. **Experiments** — domains, baselines, metrics.
7. **Results** — Pareto plots; per-type delegation table; privacy table.
8. **Ablations** — verifier, budget, model size, retry.
9. **Limitations** — no formal privacy; domains; hardware contingent.
10. **Conclusion** — mechanism finding, not system branding.

Draft source: [`paper/main.tex`](../paper/main.tex).

---

## 14. Minimum viable paper (workshop)

- **Scope:** Domain B, N=20 pilot → N=150 full; one local 8B; COLMo v0.
- **Systems:** COLMo v0, cloud-only, local-only, naive-preprocess, MinionS-style, cloud-mini, colmo-no-verifier.
- **Metrics:** F1/EM, cloud tokens, cost, canary leakage, catch rate (subset labeled).
- **Claims:** Verifier load-bearing OR negative result; privacy delta vs cloud-mini if H4 holds.
- **Effort:** ~3 weeks to workshop; remaining weeks upgrade toward full paper.

---

## 15. Implementation roadmap (6 weeks)

| Week | Focus | Engineering tasks |
|---|---|---|
| W1 | Literature + framing | Read MinionS, PAPILLON, surveys; `docs/RELATED_WORK.md`, `docs/PRE_REGISTRATION.md`; repo skeleton |
| W2 | Prototype | Protocol, COLMo v0, baselines, accounting, v0 pilot config |
| W3 | Experiments | Domain B full runs; Domain A harness; MinionS + cloud-mini baselines |
| W4 | Ablations | No-verifier, budget sweep, model size; ~150 hand labels for catch rate |
| W5 | Analysis | Pareto, error taxonomy, kill unsupported claims |
| W6 | Draft | Paper + reproducibility package |

**Current repo status (2026):** W1–W2 largely complete (harness, baselines, COLMo v0, QASPER pilot selection, Phase 2 typed diagnostic). Phase 2 static policy **dominated by local-only** on 20-paper QASPER dev pilot—verifier/escalation ablations are the next causal experiment before frozen-test evaluation.

---

## 16. Critical review

**Weaknesses:** Architecture novelty vs MinionS; cloud-mini may Pareto-dominate on cost-quality; "local is free" is false; latency often loses on short tasks; self-reported worker confidence is untrustworthy for routing.

**Reviewer attacks:** "This is MinionS with a verifier bolted on"; "Why not flash/mini in cloud?"; "Judge circularity"; "N=20 too small"; "No formal privacy."

**Avoid saying:** "Privacy-preserving", "novel architecture", "swarm", "generalizes to agentic AI" without evidence.

**Credible experiments:** Cloud-mini control included voluntarily; no-verifier ablation; canary measurement; human-audited catch rates; live cloud baseline on identical tasks.

---

## 17. Naming check

**COLMo** is descriptive but collides phonetically with **OLMo** (AI2 model family). Acceptable if the paper title stresses the **mechanism** (e.g., "Verifier-Gated Delegation from Frontier to Local Models") rather than the codename. Alternatives if collision matters: Delegate-and-Verify, FOREMAN, DISPATCH, CONDUCTOR.

---

## Strongest thesis + minimum first experiments

**Thesis:** Verification-gated delegation offloads most token volume to local 3–8B models while retaining ≥95% cloud-only quality; verification with retry/escalation is load-bearing; measured exposure reduction distinguishes local workers from cloud mini-models.

**Run first:**

1. Domain B pilot (N=20): cloud-only vs local-only vs naive-preprocess vs COLMo v0.
2. Same pilot with verifier disabled (H3 falsification test).
3. Cloud-mini-workers control.
4. Canary smoke test on boundary traffic.

Command: `uv run colmo v0-pilot --config configs/experiments/v0-domain-b-pilot.yaml`
