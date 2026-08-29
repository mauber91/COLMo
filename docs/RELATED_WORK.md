# Related work and COLMo delta

This document maps the literature COLMo must cite and states the one-sentence delta
for each adjacent area. Authoritative bibliography entries live in
[`paper/references.bib`](../paper/references.bib).

## One-sentence delta table

| Work / area | Established result | COLMo delta (one sentence) |
|---|---|---|
| **MinionS** (Narayan et al., 2025) | Cloud decomposes long-doc tasks; local chunk work; cloud aggregates at ~5.7× cost cut, ~98% quality. | COLMo targets **multi-step agentic** workflows with an explicit **verifier gate**, measured catch/recovery rates, and canary-based exposure accounting—not single-shot doc QA alone. |
| **PAPILLON** (Li et al., 2025) | Privacy-conscious **single-turn** delegation: local sanitizes queries before cloud. | COLMo inverts trust: the **cloud supervises fallible local workers** over multi-step tasks with private corpora, measuring leakage through worker outputs. |
| **FrugalGPT** (Chen et al., 2023) | LLM cascades across priced APIs reduce cost at a quality target. | COLMo adds a **local compute tier** with GPU-hour accounting and per-subtask delegation inside decomposed plans—not whole-query cascades. |
| **Hybrid LLM / RouteLLM** (Ding et al., 2024; LMSYS) | Quality-aware router picks one model per query. | COLMo routes **per subtask** within a supervisor plan with verification and retry, not a single upfront model choice. |
| **LLM agents** (ReAct, HuggingGPT, AutoGen) | Orchestrator invokes tools and sub-agents assumed reliable. | COLMo treats local workers as **stochastic and fallible**; the contribution is handling unreliability via verify/escalate under a cost objective. |
| **Speculative decoding** (Leviathan et al., 2023) | Token-level draft/verify inside one model's decode. | COLMo operates at **task granularity** across heterogeneous black-box models with semantic verification. |
| **Mixture-of-Experts** (Shazeer et al., 2017) | Learned sparse routing inside one trained model. | COLMo is **system-level** routing across independently served models separated by a privacy boundary. |
| **Federated learning** (McMahan et al., 2017) | Distributed training with gradient aggregation. | COLMo is **inference-time** task division; no training or gradient exchange. |
| **Edge / split inference surveys** (Li et al., 2025; Zhang et al., 2025) | Taxonomy of device-edge-cloud collaboration, offloading, speculative decoding. | COLMo instantiates **task-assignment + verification** with open traces and pre-registered hypotheses on agentic workloads. |
| **SLM agent economics** (Belcak et al., 2025, NVIDIA position) | SLMs suit repetitive agent subtasks; heterogeneous systems are natural. | COLMo **measures** when cloud supervision + verification pays for itself vs local-only and vs cloud-mini workers. |
| **Verifier / critic models** (Cobbe et al., 2021; Zheng et al., 2023) | Outcome and process verification improve reasoning quality. | COLMo applies verification to **delegated subtask outputs** with measured catch rate and ablation—not chain-of-thought self-check alone. |
| **RAG** (Lewis et al., 2020) | Retrieve then generate with cloud model. | COLMo asks whether **local LLM workers** add value beyond retrieval when a frontier supervisor orchestrates. |

## Verified anchor papers (read in Week 1)

| Paper | Identifier | Read for |
|---|---|---|
| Minions / MinionS | arXiv:2502.15964; ICML 2025 | Closest prior work; baseline protocol |
| PAPILLON | NAACL 2025; arXiv:2410.17127 | Privacy delegation framing; contrast |
| Collaborative Inference Edge SLMs and Cloud LLMs (survey) | arXiv:2507.16731 | Taxonomy: task assignment, division, mixture |
| Collaborative Mechanisms Between Large and Small LMs (survey) | arXiv:2505.07460 | Pipeline/hybrid/routing modes |
| FrugalGPT | arXiv:2305.05176 | Cost-aware cascades |
| Hybrid LLM | ICLR 2024 | Edge-cloud token routing |
| QASPER | EMNLP 2021 | Domain B benchmark semantics |

## Literature search queries by area

Use these queries in Semantic Scholar, Google Scholar, and arXiv. Do not treat
search results as citations until verified.

| Area | Search queries | Keywords |
|---|---|---|
| LLM agents | `LLM agent orchestrator worker planner executor` | ReAct, tool use, multi-agent |
| Hierarchical agents | `hierarchical LLM agent decomposition supervisor` | plan-and-execute, manager-worker |
| Edge AI | `edge LLM inference offloading device cloud` | split computing, edge intelligence |
| Local LLM inference | `on-device small language model inference Ollama vLLM` | SLM, on-device |
| Model routing | `LLM router cost quality tradeoff RouteLLM` | model selection, cascade |
| Mixture of experts | `mixture of experts sparse routing transformer` | MoE, Switch Transformer |
| Speculative decoding | `speculative decoding draft verify LLM` | Medusa, EAGLE |
| Federated learning | `federated learning large language model survey` | FedAvg, privacy-preserving training |
| Privacy-preserving inference | `privacy preserving LLM inference local remote` | PII, differential privacy inference |
| RAG | `retrieval augmented generation long document QA` | Self-RAG, RAPTOR |
| Verifier / critic | `LLM verifier critic self-correction process reward` | LLM-as-judge, outcome verification |
| Cascaded inference | `cascaded inference weak strong language model` | model cascade, FrugalGPT |
| Anytime inference | `early exit inference anytime prediction neural network` | BranchyNet, adaptive compute |
| Cost-aware inference | `cost efficient LLM inference API budget` | token budget, quality-cost Pareto |

## Positioning (current evidence)

The defensible contribution today is an engineering diagnostic and
reproducibility harness: strict contracts, request/citation traces,
failure-inclusive paired analysis, document-cluster uncertainty, runtime price
sensitivity, Pareto dominance, and resumable provenance-matched cells.

The next scientific contribution is conditional: identify when a real cloud
verifier/retry/escalation intervention corrects enough frozen local errors to
justify its overhead. Until that experiment is run, do not describe COLMo as
verifier-gated, quality-preserving, cheaper in deployment, or private.

On the frozen 20-paper QASPER development diagnostic, static planning plus echo
synthesis is **dominated by local-only** across quality, cost, cloud units, and
latency. The causal next step is frozen-output verifier and escalation ablations
with a live cloud baseline on identical tasks.
