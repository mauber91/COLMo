# Related Work — One-Sentence Delta Table

| Paper / System | What they do | COLMo delta (one sentence) |
|----------------|--------------|----------------------------|
| **MinionS** (Narayan et al., ICML 2025) | Cloud decomposes into chunk-level subtasks via generated code; local 3–8B executes in parallel; cloud aggregates — 5.7× cost cut, 97.9% quality. | COLMo adds an **independent verifier gate** (schema → evidence → spot-check) with retry/escalation before aggregation, and **measures canary leakage** across the privacy boundary. |
| **PAPILLON** (Li et al., NAACL 2025) | DSPy-optimized single-turn pipeline: local model rewrites/redacts user query before sending to cloud API — 85.5% quality, 7.5% PII leakage on PUPA. | COLMo targets **multi-step agentic workflows** over long private corpora (not single-turn query rewriting) with structured subtask delegation and per-step verification. |
| **MINION** (Narayan et al., 2025) | Naïve local↔cloud chat; local holds full context — 30.4× cost cut, 87% quality. | COLMo uses structured decomposition + verification instead of free-form multi-turn chat, aiming for MinionS-level quality with explicit error catching. |
| **FrugalGPT** (Chen et al., 2023) | Cascade/routing across cloud models of varying cost to reduce spend. | COLMo routes to **local** workers (privacy-preserving) with a verifier, not cheaper cloud models; includes cloud-mini control explicitly. |
| **Hybrid LLM** (Ding et al., 2024) | Distilled small model handles easy queries; cloud handles hard ones via learned router. | COLMo uses a **static type-based router** on decomposed subtasks (not query-difficulty routing) with supervisor verification, not a learned cascade. |
| **LLM-as-judge / self-consistency** | Model verifies its own outputs via sampling or rubric scoring. | COLMo separates **worker** (local) from **verifier** (cloud spot-check on filtered evidence only) — independent verification, not self-check. |
| **ReAct / tool agents** | Single model alternates reasoning and tool calls. | COLMo is a **two-tier architecture** (cloud supervisor + local workers) with explicit privacy boundary accounting, not monolithic agent. |
| **Speculative decoding** | Small model drafts, large model verifies tokens. | COLMo verifies **task outputs** (structured evidence), not token-level drafts — orthogonal technique. |
| **FedLLM / split inference** | Distributed inference across parties for training or inference privacy. | COLMo focuses on **delegation protocols** and empirical cost–quality–privacy measurement, not cryptographic or split-compute guarantees. |

## Surveys to read

1. **Collaboration between LLMs and SLMs** — search for 2024–2025 survey papers on small–large model collaboration (on-device + cloud).
2. **Efficient LLM inference surveys** — routing, cascading, and speculative methods.

## Key citations

```bibtex
@inproceedings{narayan2025minions,
  title={Cost-efficient Collaboration between On-device and Cloud Language Models},
  author={Narayan, Anirudh and others},
  booktitle={ICML},
  year={2025}
}

@inproceedings{li2025papillon,
  title={PAPILLON: Privacy Preservation from Internet-based and Local Language Model Ensembles},
  author={Li, Siyan and others},
  booktitle={NAACL},
  year={2025}
}
```

## Positioning sentence (for paper intro)

> MinionS shows that cloud–local decomposition recovers frontier quality at lower cloud cost; PAPILLON shows that local models can gate single-turn API access to reduce PII exposure. We ask whether an explicit **verification gate** in multi-step delegation further improves reliability, and whether **local workers** still win on privacy when cheap cloud mini-models are available as workers.
