# Related work and COLMo's current delta

| Work | Established result | Relevance to current COLMo |
|---|---|---|
| Minions / MinionS (Narayan et al., 2025) | Local–remote protocols can trade remote cost for quality on long-context tasks; MinionS uses cloud decomposition and local chunk work. | COLMo currently reproduces the systems question with stricter trace/provenance controls, but its static policy is dominated by local-only and does not replicate MinionS's quality result. |
| PAPILLON (Li et al., 2025) | Local/API pipelines can optimize a privacy-conscious single-turn delegation objective over PII-bearing queries. | COLMo does not claim privacy and evaluates long-document cost/quality mechanics instead. |
| FrugalGPT (Chen et al., 2023) | Cascades across priced model APIs can reduce cost at a target quality. | COLMo measures a local-compute tier and includes measured runtime rather than treating local work as free. |
| Hybrid LLM (Ding et al., 2024) | A quality-aware router can choose small versus large models per query. | COLMo intentionally uses an inspectable static route until a cloud intervention proves useful; learned routing is premature. |
| QASPER (Dasigi et al., 2021) | Scientific-paper QA requires multiple answer types and evidence over long documents. | COLMo preserves multi-gold annotations, evidence, unanswerable semantics, and paper-level statistical clusters. |

## Positioning

The defensible contribution today is an engineering diagnostic and
reproducibility harness: strict contracts, request/citation traces,
failure-inclusive paired analysis, document-cluster uncertainty, runtime price
sensitivity, Pareto dominance, and resumable provenance-matched cells.

The next scientific contribution is conditional: identify when a real cloud
verifier/retry/escalation intervention corrects enough frozen local errors to
justify its overhead. Until that experiment is run, do not describe COLMo as
verifier-gated, quality-preserving, cheaper in deployment, or private.

Authoritative bibliography entries are maintained in `paper/references.bib`.
