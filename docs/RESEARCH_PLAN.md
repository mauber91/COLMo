# COLMo Research Plan

**COLMo** — *Cloud Orchestrated Local Models*

An empirical study of **cloud-orchestrated local execution**: a frontier cloud model handles planning and supervision (low token volume); locally hosted workers do token-heavy processing over private corpora (high token volume, near-zero marginal cost). We measure whether this split cuts cloud spend without sacrificing quality — and what role verification and privacy play in making it work.

---

## 1. Positioning decision (the load-bearing call)

### The economic thesis

Cloud APIs charge per token. On context-heavy tasks (long documents, codebases, tool workflows), the dominant cost is **reading** — not reasoning. COLMo's bet: let the cloud model do the **complex, low-volume** work (decompose, route, verify, synthesize) and push **token-heavy execution** to local models that already hold the private data.

This is not a new decomposition idea — it is already published:

- **MinionS** (Narayan et al., ICML 2025): cloud decomposes → local executes in parallel on chunks → cloud aggregates. Reports **5.7×** cloud cost reduction at **97.9%** of remote-only quality. No independent verification gate; trust is implicit in decomposition quality.
- **PAPILLON** (Li et al., NAACL 2025): single-turn privacy-conscious delegation via DSPy-optimized prompt rewriting. **85.5%** quality retention, **7.5%** PII leakage on PUPA. Does not address multi-step agentic workflows.

**Our frame:** an empirical measurement study of whether **supervised local execution** achieves the MinionS cost savings on harder multi-step workflows — and whether **verification** is what makes aggressive offloading safe at scale. Not a new architecture claim; a cost–quality–privacy characterization.

**Killer control (included voluntarily):** frontier supervisor + cheap **cloud mini-workers** (e.g. GPT-4o-mini) doing the same subtasks. If mini-tier cloud models win on cost–quality, the economic argument for local workers weakens and **privacy** (canary-measured exposure reduction) becomes the surviving reason to prefer local.

**Venue targets:** efficient-ML or agents workshop first; EMNLP Industry or MLSys as stretch.

---

## 2. Thesis

**Cloud thinks; local reads.** A frontier supervisor offloads most token volume to locally hosted workers while retaining ≥95% of cloud-only task quality and ≥3× reduction in cloud token cost. The cloud model plans, routes, verifies, and synthesizes; local models execute subtasks over private context at near-zero marginal cost.

**Verification** is the mechanism that makes aggressive offloading safe — not the primary motivation. Independent checks (schema → evidence-consistency → spot-check → retry/escalate) catch local worker errors before they compound. **Privacy** (canary leakage rate) is what distinguishes local workers from cloud mini-models when the cost–quality Pareto is comparable.

### Local model regime (DGX Spark)

Original MinionS experiments used 3–8B on-device models. This project targets **Qwen3-27B** (dense) or **Qwen3-35B-A3B** (MoE, ~3B active) on **NVIDIA DGX Spark**. Implications:

- Quality gap vs frontier likely **smaller** → verification value shifts from "compensate for weak locals" to "catch delegation errors in multi-step workflows."
- Cloud cost savings may be **smaller** (locals handle more competently) → privacy and verifier catch-rate become primary differentiators.
- Latency tradeoffs change: 27B on Spark is fast enough for parallel subtask execution but still slower per-token than 8B on phone-class hardware.

---

## 3. Research questions

| ID | Question |
|----|----------|
| RQ1 | Does cloud-orchestrated local execution match ≥95% of cloud-only quality at ≥3× lower cloud token cost? |
| RQ2 | Is the verifier loop load-bearing (no-verifier ablation drops quality or increases errors)? |
| RQ3 | Do local workers reduce canary leakage vs cloud-mini-workers at comparable quality? |
| RQ4 | Which verification stages (schema, evidence-consistency, spot-check) contribute most to catch-rate? |
| RQ5 | How does local model scale (8B vs 27B vs 35B-A3B) affect the cost–quality–privacy Pareto frontier? |

---

## 4. Hypotheses (pre-registered — see `docs/PRE_REGISTRATION.md`)

| ID | Hypothesis | Falsification criterion |
|----|------------|-------------------------|
| H1 | COLMo v0 achieves ≥95% of cloud-only exact-match/F1 on Domain B | <90% on full run |
| H2 | COLMo v0 reduces cloud token cost by ≥3× vs cloud-only | <2× reduction |
| H3 | Removing the verifier drops quality by ≥5 pp OR increases retry count without quality gain | Quality within 2 pp of full system |
| H4 | Local workers leak fewer injected canaries than cloud-mini-workers at matched quality (±3 pp) | Leakage within 2 pp |
| H5 | Evidence-consistency checks catch ≥60% of hand-labeled bad delegations | <40% catch-rate |

---

## 5. System design — COLMo v0

```
User query + private corpus (local)
        │
        ▼
┌───────────────────┐
│ Cloud: Decompose  │  ← sees only task metadata, not raw docs
└────────┬──────────┘
         │ subtask specs (typed)
         ▼
┌───────────────────┐
│ Static router     │  route by subtask type: extract | summarize | compare | classify
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ Local: Delegate   │  ← Qwen3 on DGX Spark; reads private chunks
└────────┬──────────┘
         │ structured output
         ▼
┌───────────────────┐
│ Verify loop       │
│  1. Schema check  │
│  2. Evidence      │  ← output cites span from local chunk?
│  3. Spot-check    │  ← cloud re-reads filtered evidence only
│  → accept | retry | escalate
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ Cloud: Synthesize │  ← aggregates verified outputs
└───────────────────┘
```

**Components:**
- One frontier API model (supervisor + verifier spot-checks)
- One local model on DGX Spark (vLLM/Ollama OpenAI-compatible endpoint)
- Static type-based router (no learned router in v0)
- JSONL accounting: tokens, cost, latency, bytes crossing privacy boundary
- SQLite response cache keyed by `(model, prompt_hash, temperature)`

**Privacy boundary:** bytes and canary strings sent from local → cloud. Logged per subtask.

---

## 6. Domains and tasks

| Domain | Task | Dataset | Size | Primary metrics |
|--------|------|---------|------|-----------------|
| **A** | Code localization / QA | SWE-bench Lite (localization subset) or RepoQA | ~150 | pass@1, file hit rate |
| **B** | Doc QA over private corpus | QASPER subset + FinanceBench subset | ~150 | F1, exact match |
| **C** | Multi-step tool workflow | WorkBench-style synthetic | ~50 | task success rate |

**MVP (Week 2 pilot):** Domain B, N=20.

---

## 7. Baselines

| System | Description |
|--------|-------------|
| **cloud-only** | Frontier model sees full context (upper bound; privacy oracle) |
| **local-only** | Qwen3 on Spark sees full context (no cloud) |
| **naive-preprocess** | Local redacts/summarizes → cloud answers (PAPILLON-style single-turn) |
| **minions-style** | MinionS decompose/execute/aggregate without verifier gate |
| **cloud-mini-workers** | Frontier decomposes; GPT-4o-mini executes subtasks (privacy control) |
| **colmo-v0** | Full system |
| **colmo-no-verifier** | Ablation: skip verify loop, direct synthesize |

All baselines share the same harness, prompts (versioned), cache, and accounting.

---

## 8. Metrics

### Quality
- Domain B: token-level F1, exact match (normalized)
- Domain A: localization pass@1
- Domain C: workflow success (binary)

### Cost
- Cloud input/output tokens per example
- Estimated USD (model-specific pricing table in config)
- Cloud:local token ratio

### Latency
- End-to-end wall clock
- Per-stage breakdown (decompose, delegate, verify, synthesize)

### Privacy
- **Canary leakage rate:** fraction of injected canary strings appearing in cloud-bound messages
- **Boundary bytes:** total bytes sent local → cloud per example
- Compare vs cloud-only (trivially 100% exposure) and cloud-mini-workers

### Verifier
- Catch-rate on hand-labeled bad delegations (~150 examples, Week 4)
- Retry count, escalation rate
- False reject rate (good outputs sent back for retry)

---

## 9. Ablations (Week 4)

| Ablation | What it tests |
|----------|---------------|
| No verifier | Is verification load-bearing? (H3) |
| Verification budget (0 / 1 / 3 spot-checks) | Diminishing returns |
| Model size sweep (8B / 27B / 35B-A3B) | H5, local capability |
| No retry (escalate immediately) | Retry value |
| Schema-only / evidence-only verifier | Stage contribution (H4) |

---

## 10. Failure modes and mitigations

| Failure | Signal | Mitigation |
|---------|--------|------------|
| Verifier too strict | High retry, no quality gain | Relax schema; budget spot-checks |
| Verifier too loose | Canary leakage; bad synthesis | Add evidence-consistency; hand-label audit |
| Local model hallucinates citations | Evidence check fails | Retry with narrower chunk; escalate |
| Cloud-mini wins on cost–quality | COLMo not competitive | Reframe paper around privacy Pareto |
| Decomposition leaks context | Canary in subtask specs | Spec templates with no raw spans |
| DGX Spark OOM on 27B | Local OOM errors | Fall back to 35B-A3B MoE or quantization |

---

## 11. Related work (summary)

See `docs/RELATED_WORK.md` for full one-sentence-delta table.

**Key surveys to read:**
- LLM–SLM collaboration surveys (2024–2025)
- Routing / cascade literature (FrugalGPT, hybrid inference)

---

## 12. Experimental protocol

1. Freeze prompts and config before pilot (`prompts/v1/`)
2. Run all systems on identical example splits with fixed seeds
3. Log every LLM call to JSONL before any post-processing
4. Primary analysis on pre-registered hypotheses; exploratory on Pareto
5. Hand-label delegation quality subset before claiming catch-rate

**Pilot (N=20):** validate metrics pipeline, canary detection, cost projection.
**Full run (N=150 per domain):** primary results.

---

## 13. Six-week roadmap

| Week | Deliverables |
|------|-------------|
| **W1** | Lit review, pre-registration, harness skeleton + logging |
| **W2** | COLMo v0 + baselines, Domain B pilot (N=20), freeze prompts |
| **W3** | Full Domain B + Domain A runs, MinionS-style + cloud-mini baselines |
| **W4** | Ablations, Domain C, hand-label ~150 delegations |
| **W5** | Pareto analysis, error taxonomy, kill unsupported claims |
| **W6** | Paper draft + reproducibility package |

---

## 14. Paper outline

1. **Introduction** — context-heavy LLM work is token-expensive; cloud-orchestrated local execution is published (MinionS) but not characterized with verification and privacy measurement on harder workflows.
2. **Related work** — MinionS, PAPILLON, cascades, agent verification.
3. **Problem formulation** — verifier-gated delegation; privacy boundary definition.
4. **COLMo v0** — minimal system (not claiming novelty of decomposition).
5. **Experimental setup** — DGX Spark, Qwen3-27B/35B-A3B, domains, baselines, metrics.
6. **Results** — cost–quality–privacy Pareto; ablations.
7. **Analysis** — error taxonomy; when verification matters; catch-rate.
8. **Limitations** — single machine, English only, static router, simulated PII canaries.
9. **Conclusion** — supervised local execution cuts cloud spend; verification makes offloading safe; privacy is the local-worker advantage when cloud-mini is competitive on cost–quality.

---

## 15. Critical review / risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| "Just MinionS + if-statement" | High | Frame as measurement; voluntary cloud-mini control; catch-rate ground truth |
| 27B local is "unfair" to MinionS | Medium | Include 8B sweep ablation; report Pareto across sizes |
| Canary ≠ real PII | Medium | Acknowledge; cite PAPILLON PUPA methodology; plan PUPA eval as stretch |
| API cost overrun | Medium | SQLite cache; pilot cost projection; subset first |
| Verifier spot-checks leak evidence | Low | Log boundary bytes; cap evidence sent to cloud |

---

## 16. Naming

- **COLMo** — Cloud Orchestrated Local Models
- Avoid "secure" or "private" in system name — measure privacy, don't claim it
- Paper title candidate: *"Does Verification Matter? An Empirical Study of Gated Local–Cloud Delegation"*

---

## 17. Reproducibility package (Week 6)

- [ ] `configs/` with frozen hyperparameters and model endpoints
- [ ] `prompts/v1/` versioned prompt templates
- [ ] `scripts/run_pilot.py` and `scripts/run_full.py`
- [ ] JSONL logs + analysis notebooks
- [ ] Docker Compose for harness (local endpoint external)
- [ ] `results/` with checksums for primary tables
