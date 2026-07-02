---
name: COLMo Research Plan
overview: Develop the COLMo idea into a publishable empirical paper on verifier-gated delegation from a frontier cloud model to local 3-8B models, positioned against MinionS/PAPILLON, with a 6-week single-engineer roadmap.
todos:
  - id: persist-plan
    content: Write the full research plan to docs/RESEARCH_PLAN.md and add a repo README skeleton
    status: pending
  - id: lit-review
    content: Run related-work queries; read MinionS, PAPILLON, and the two LLM-SLM collaboration surveys; write one-sentence-delta table and pre-registration doc with frozen hypotheses
    status: pending
  - id: harness
    content: "Scaffold Python harness: cloud + local (Ollama/MLX) adapters, JSONL accounting logger (tokens, cost, latency, boundary bytes), SQLite response cache, versioned prompts"
    status: pending
  - id: mvp-data
    content: "Prepare Domain B MVP data: QASPER or FinanceBench subset (~150) plus PII canary-injection pipeline and leakage detector"
    status: pending
  - id: baselines
    content: Implement cloud-only, local-only, naive-preprocess, and cloud-mini-workers baselines under one shared scaffold
    status: pending
  - id: colmo-core
    content: "Implement COLMo v0: decompose -> static route -> delegate -> verify (schema/evidence/spot-check) -> retry/escalate -> synthesize"
    status: pending
  - id: pilot
    content: Run 20-example pilot across all systems incl. no-verifier ablation; validate metrics pipeline, canary detection, and project full-run API costs
    status: pending
isProject: false
---

# COLMo Research Development Plan

## Positioning decision (the load-bearing call)
- The naive idea is already published: MinionS (ICML 2025) does cloud-decompose / local-execute / cloud-aggregate at 5.7x cost reduction, 97.9% quality; PAPILLON (NAACL 2025) owns single-turn privacy delegation.
- Frame the paper as an empirical measurement study of **verifier-gated delegation in multi-step agentic workflows** (codebase QA, doc QA over private corpora, tool workflows) - not as a new architecture.
- Include the killer control voluntarily: frontier supervisor + cheap cloud mini workers. If it wins on cost-quality, the paper's center of gravity shifts to privacy (canary-measured exposure reduction).
- Target: workshop paper first (efficient-ML / agents workshop), EMNLP industry or MLSys as stretch.

## Thesis
Verification-gated delegation lets a frontier supervisor offload most token volume to 3-8B local models while retaining >=95% of cloud-only quality; independent verification with retry/escalation is the load-bearing mechanism, and measured privacy-exposure reduction is what distinguishes local workers from cloud mini-models.

## Minimal system (COLMo v0)
One frontier API model + one local 8B (Ollama/MLX) + static type-based router + verify loop (schema -> evidence-consistency -> spot-check -> accept/retry/escalate) + JSONL accounting layer logging tokens, cost, latency, and bytes/canaries crossing the privacy boundary.

## First experiments (Week 2 pilot, N=20, Domain B doc-QA)
- COLMo v0 vs cloud-only, local-only, naive-preprocess
- No-verifier ablation (if quality holds without it, thesis is wrong - find out early)
- Cloud-mini-workers control
- Canary leakage smoke test

## 6-week roadmap
- W1: lit review (MinionS, PAPILLON, surveys, routing), pre-registered hypotheses, harness skeleton + logging
- W2: protocol + COLMo v0 + baselines + pilot + freeze prompts
- W3: full runs Domain B (QASPER/FinanceBench + canaries) and Domain A (RepoQA / SWE-bench Lite localization), incl. MinionS-style and cloud-mini baselines
- W4: ablations (verifier off, verification budget, model size sweep, no-retry), Domain C (WorkBench-style workflows), hand-label ~150 delegations for catch-rate ground truth
- W5: Pareto analysis, error taxonomy, kill unsupported claims
- W6: draft + reproducibility package

Full detail (17 sections: hypotheses, metrics, ablations, failure modes, related-work queries, outline, critical review, naming) is in the chat response; first todo persists it into the repo.