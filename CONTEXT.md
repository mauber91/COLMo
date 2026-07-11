# COLMo — LLM Context Document

> **Purpose:** Give any LLM agent full project context in one read.  
> **Last updated:** 2026-07-09  
> **Repo:** `/Users/mberlanga/dev/COLMo` (branch `main`)

---

## 1. What this project is

**COLMo** = **Cloud Orchestrated Local Models**

An empirical research project (paper + open harness) testing a **cost-arbitrage architecture** for LLM workloads over private, context-heavy corpora.

### Core thesis: cloud thinks; local reads


| Tier                                  | Role                                     | Token volume | Cost          |
| ------------------------------------- | ---------------------------------------- | ------------ | ------------- |
| **Cloud supervisor** (SOTA Model)     | Decompose, route, verify, synthesize     | Low          | $$$ per token |
| **Local workers** (Qwen on DGX Spark) | Read chunks, extract, summarize, compare | High         | ~$0 marginal  |


The cloud model **never sees the full private document** — only subtask specs and filtered worker outputs. Savings come from keeping token-heavy reading local.

**Verification** (schema → evidence → spot-check → retry/escalate) is the **safety mechanism** that makes aggressive offloading reliable — not the primary motivation.

**Privacy** (canary leakage across the local→cloud boundary) is the **fallback differentiator** when cheap cloud mini-workers match on cost–quality.

### What COLMo is NOT

- Not a new model — it is a **delegation protocol + measurement harness**
- Not claiming novelty over MinionS decomposition — framing is **empirical characterization** with verification and privacy measurement
- Not a product — research codebase targeting a workshop / industry-track paper



### Positioned against

- **MinionS** (ICML 2025): cloud decompose → local execute → cloud aggregate; 5.7× cost cut, 97.9% quality; **no verifier**
- **PAPILLON** (NAACL 2025): single-turn query rewriting for privacy; not multi-step workflows

**Killer control:** `cloud-mini-workers` — same protocol but GPT-4o-mini executes subtasks in the cloud. If this wins on cost–quality, the economic case for local weakens.

---



## 2. COLMo v0 architecture

```
User query + private corpus (local)
        │
        ▼
┌───────────────────┐
│ Cloud: Decompose  │  ← metadata only, not raw docs
└────────┬──────────┘
         │ typed subtask specs
         ▼
┌───────────────────┐
│ Static router     │  extract | summarize | compare | classify
└────────┬──────────┘
         ▼
┌───────────────────┐
│ Local: Delegate   │  ← reads private chunks on Spark
└────────┬──────────┘
         ▼
┌───────────────────┐
│ Verify loop       │  schema → evidence → spot-check → accept/retry/escalate
└────────┬──────────┘
         ▼
┌───────────────────┐
│ Cloud: Synthesize │
└───────────────────┘
```

Implementation: `colmo/systems/colmo_v0.py`

---



## 3. Research questions & pre-registered hypotheses


| ID     | Hypothesis                                                           | Falsification                      |
| ------ | -------------------------------------------------------------------- | ---------------------------------- |
| **H1** | COLMo v0 ≥95% of cloud-only F1                                       | <90% of cloud-only F1              |
| **H2** | ≥3× cloud token reduction vs cloud-only                              | <2× reduction                      |
| **H3** | Verifier is load-bearing (no-verifier ablation hurts)                | Quality within 2 pp of full system |
| **H4** | Local workers leak fewer canaries than cloud-mini at matched quality | Leakage within 2 pp                |
| **H5** | Evidence checks catch ≥60% of bad delegations                        | <40% catch-rate                    |


Full detail: `docs/PRE_REGISTRATION.md`, `docs/RESEARCH_PLAN.md`

---



## 4. Experiment domains


| Domain      | Task                       | Dataset                   | Size             | Status                       |
| ----------- | -------------------------- | ------------------------- | ---------------- | ---------------------------- |
| **B** (MVP) | Doc QA over private corpus | QASPER subset             | 150 (pilot N=20) | **Active** — data downloaded |
| **A**       | Code localization / QA     | SWE-bench Lite / RepoQA   | ~150             | Not started                  |
| **C**       | Multi-step tool workflow   | WorkBench-style synthetic | ~50              | Not started                  |


---



## 5. Baselines (all implemented)


| System key           | Module                                       | Description                              |
| -------------------- | -------------------------------------------- | ---------------------------------------- |
| `cloud-only`         | `colmo.systems.baselines.cloud_only`         | Frontier sees full doc (quality ceiling) |
| `local-only`         | same module                                  | Local sees full doc (quality floor)      |
| `naive-preprocess`   | `colmo.systems.baselines.naive_preprocess`   | Local summarizes → cloud answers         |
| `minions-style`      | `colmo.systems.baselines.minions_style`      | MinionS protocol, no verifier            |
| `cloud-mini-workers` | `colmo.systems.baselines.cloud_mini_workers` | Cheap cloud executes subtasks            |
| `colmo-v0`           | `colmo.systems.colmo_v0`                     | Full system                              |
| `colmo-no-verifier`  | `colmo.systems.baselines.minions_style`      | Ablation: skip verify loop               |


---



## 6. Repository layout

```
colmo/                      # Python package
  harness/
    adapters/               # Cloud + local OpenAI-compatible adapters
    accounting.py           # JSONL token/cost/latency/boundary logger
    cache.py                # SQLite response cache
    prompts.py              # Versioned prompt loader
  systems/
    colmo_v0.py             # Full COLMo system
    baselines/              # All comparison systems
  data/
    canary.py               # Canary injection, chunking, DocExample
    qasper.py               # QASPER download + subset builder
  metrics/__init__.py       # token_f1, exact_match, canary_leakage_rate
  runner.py                 # build_adapters(), build_systems(), load_config()
configs/
  default.yaml              # Committed defaults
  local.yaml.example        # Template (copy to local.yaml)
  local.yaml                # Gitignored — user's Spark IP + keys
prompts/v1/                 # Frozen prompt templates (decompose, delegate, verify, etc.)
scripts/
  download_qasper.py        # Fetch QASPER dev → JSONL subset
  run_pilot.py                # Run N=20 pilot across systems
docs/                       # Research plan, pre-registration, related work
research/initial-fable.md     # Origin notes + DGX Spark deployment context
paper/                        # LaTeX draft (skeleton — abstract only filled)
results/                      # Gitignored experiment outputs
data/domain_b/                # Gitignored — qasper_subset.jsonl
```

---



## 7. Infrastructure & deployment



### Cloud supervisor

- **Model:** `latest SOTA model by OpenAI (or equivalent from other companies)`
- **Env:** `OPENAI_API_KEY`



### Local worker (DGX Spark via Tailscale)

- **Endpoint:** `http://100.82.97.34:8000/v1`
- **Model:** `qwen36-ultimate` (vLLM; also exposes `aeon`, `aeon-fast`, `qwen36-ultimate`, etc. this model is based on Qwen3.6-27B)
- **Env:** `LOCAL_API_KEY=EMPTY` (vLLM accepts any bearer token)
- **Note:** Reasoning model — may return `reasoning` field instead of `content` at low `max_tokens`; adapter handles fallback. Use `max_tokens: 8192` for local (not strict).



### Config

```bash
cp configs/local.yaml.example configs/local.yaml
export OPENAI_API_KEY=sk-...
export LOCAL_API_KEY=EMPTY
```

---



## 8. What has been done



### Scaffold (complete)

- [x] Full research plan (`docs/RESEARCH_PLAN.md`, 17 sections)
- [x] Pre-registration (`docs/PRE_REGISTRATION.md`)
- [x] Related work table (`docs/RELATED_WORK.md`)
- [x] Python harness: adapters, cache, accounting, prompts
- [x] All 7 systems implemented under shared scaffold
- [x] Canary injection + leakage detection pipeline
- [x] Metrics: token F1, exact match, canary leakage, cost reduction ratio
- [x] Paper LaTeX skeleton (`paper/main.tex`) with abstract



### Data (complete for Domain B)

- [x] `scripts/download_qasper.py` — downloads QASPER dev from official S3 release
- [x] 150-example frozen subset (`data/domain_b/qasper_subset.jsonl`, seed=42)
- [x] Document lengths: 1,254–13,483 words (median ~3,446)
- [x] Pilot uses first 20 rows; full run uses all 150



### Harness hardening (complete)

- [x] `timeout_seconds` from config wired to adapters (600s for long docs)
- [x] `max_tokens` per adapter (8192 local, 4096 cloud)
- [x] Reasoning-model response handling (`content` / `reasoning` fallback)
- [x] `run_pilot.py`: `--limit N`, `--systems`, per-example progress logging



### Experiments run


| Run             | File                            | Systems      | Mode           | Result                                             |
| --------------- | ------------------------------- | ------------ | -------------- | -------------------------------------------------- |
| Dry-run pilot   | `results/pilot_summary.json`    | All 7        | Mock responses | Harness validated; F1=0 (mock answers)             |
| Live local-only | `results/pilot_local_only.json` | `local-only` | Real Spark     | **mean F1=0.23**, EM=0.05, 0 cloud tokens, ~15 min |


**Not yet run:** live pilot with cloud systems (`cloud-only`, `colmo-v0`, baselines) — requires `OPENAI_API_KEY`.

### Naming (settled)

- **COLMo** = Cloud Orchestrated Local Models (not "Cloud-Offloaded Local Model Orchestration")

---



## 9. How to interpret results



### `pilot_summary.json` / `pilot_local_only.json` structure

```json
{
  "summary": { "<system>": { "mean_f1", "mean_em", "total_cloud_tokens", "total_cost_usd", ... } },
  "per_example": { "<system>": [ { "example_id", "answer", "gold", "f1", "cloud_tokens", "local_tokens", ... } ] }
}
```



### Key metrics


| Metric                    | Meaning                                                                                                                   |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `f1`                      | Token-level F1 (primary quality metric). **Low F1 ≠ wrong answer** — verbose local answers vs short gold spans depress F1 |
| `em`                      | Exact match after normalization (strict; usually low on QASPER)                                                           |
| `cloud_tokens`            | Total cloud API tokens — **primary cost metric**                                                                          |
| `cost_usd`                | Estimated cloud API spend                                                                                                 |
| `boundary_bytes`          | Bytes crossing local→cloud privacy boundary                                                                               |
| `canary_leakage`          | Fraction of injected canary strings found in cloud-bound messages                                                         |
| `retries` / `escalations` | COLMo verify-loop activity                                                                                                |




### Comparison logic (when multiple systems exist)

```
H1: colmo_v0_f1 / cloud_only_f1 >= 0.95
H2: cloud_only_tokens / colmo_v0_tokens >= 3.0
H3: colmo_v0_f1 - colmo_no_verifier_f1 >= 0.05
```

**Sanity checks:**

- COLMo must beat `naive-preprocess` or orchestration adds no value
- If `cloud-mini-workers` beats COLMo on cost+quality, reframe around privacy (H4)

---



## 10. What is next (priority order)



### Immediate — complete Domain B pilot (Week 2)

1. Set `OPENAI_API_KEY` and run live pilot:
  ```bash
   rm -f .cache/responses.sqlite   # clear dry-run cache
   python scripts/run_pilot.py --config configs/local.yaml
  ```
2. Start with `--limit 5` on `colmo-v0` + `cloud-only` to estimate time/cost before full N=20
3. Compare all systems in `results/pilot_summary.json`
4. **Go/no-go:** if COLMo v0 can't beat naive-preprocess on F1, rethink before scaling



### Short-term — full Domain B run (Week 3)

- [ ] `scripts/run_full.py` for N=150 (not yet implemented)
- [ ] Full QASPER evaluation with all baselines
- [ ] Cost projection and Pareto plots from JSONL logs



### Medium-term (Weeks 4–6)

- [ ] Domain A (code QA) and Domain C (tool workflows)
- [ ] Ablations: verifier stages, model size sweep (8B/27B/35B-A3B)
- [ ] Hand-label ~150 delegations for catch-rate ground truth (H5)
- [ ] Fill paper sections in `paper/main.tex`
- [ ] Reproducibility package: Docker Compose, frozen results with checksums



### Known gaps / tech debt

- [ ] `scripts/run_full.py` missing
- [ ] No analysis notebook or `summarize_results.py` for cross-system comparison tables
- [ ] FinanceBench subset not implemented (QASPER only for Domain B)
- [ ] Local model in config says `qwen36-ultimate`; research plan references Qwen3.6-27B — actual Spark deployment uses vLLM model aliases
- [ ] Token F1 metric penalizes verbose correct answers; may want answer-normalization or LLM-as-judge for paper

---



## 11. Key commands

```bash
# Setup
pip install -e ".[dev]"
cp configs/local.yaml.example configs/local.yaml

# Data
python scripts/download_qasper.py

# Experiments
python scripts/run_pilot.py --config configs/local.yaml --dry-run
python scripts/run_pilot.py --config configs/local.yaml --systems colmo-v0 cloud-only --limit 5
python scripts/run_pilot.py --config configs/local.yaml

# Tests
pytest
```

---



## 12. Key files to read for deeper context


| File                        | Contents                                           |
| --------------------------- | -------------------------------------------------- |
| `docs/RESEARCH_PLAN.md`     | Full 17-section plan, roadmap, paper outline       |
| `docs/PRE_REGISTRATION.md`  | Frozen hypotheses and analysis plan                |
| `docs/RELATED_WORK.md`      | One-sentence delta vs prior work                   |
| `research/initial-fable.md` | Origin story, risks, naming discussion             |
| `colmo/systems/colmo_v0.py` | Core system loop                                   |
| `colmo/data/canary.py`      | DocExample, chunking, canary injection             |
| `colmo/data/qasper.py`      | QASPER download and gold-answer extraction         |
| `configs/default.yaml`      | Frozen experiment constants                        |
| `prompts/v1/`               | All prompt templates (versioned, frozen pre-pilot) |


---



## 13. Conventions for agents working in this repo

- **Minimize scope** — focused diffs; match existing patterns
- **Do not commit** `configs/local.yaml`, `results/`, `data/domain_b/`, `.cache/` (gitignored)
- **Do not commit** unless explicitly asked
- **Prompts are frozen** at `prompts/v1/` — changes require explicit version bump
- **Pre-registered hypotheses** in `docs/PRE_REGISTRATION.md` should not be changed without user approval
- **Paper title candidate:** *"Does Verification Matter? An Empirical Study of Gated Local–Cloud Delegation"*
- **Primary author context:** single-engineer, 6-week roadmap, DGX Spark over Tailscale

