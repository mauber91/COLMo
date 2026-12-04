# COLMo — Cloud-Orchestrated Local Model Harness

COLMo is a local-first orchestration harness that lets you use **SOTA cloud models**
(Claude Sonnet/Opus, GPT-4.1/4o, OpenRouter, or any OpenAI-compatible model) to
**plan, verify, selectively escalate, and synthesize** while **local small models**
(Ollama, LM Studio, vLLM, MLX, llama.cpp) do the token-heavy reading and extraction.

## Quickstart (2 minutes)

### 1. Install & initialize

```bash
make sync

# Zero-setup interactive demo (no API keys or GPU required):
uv run colmo init --demo

# Or auto-detect running local servers (Ollama/vLLM/LM Studio/MLX) & cloud API keys:
uv run colmo init
```

### 2. Launch COLMo Studio + OpenAI-Compatible Gateway

```bash
uv run colmo serve --demo
# Open http://127.0.0.1:8420
```

COLMo Studio includes:
- **Orchestrate Workbench**: upload files or pick a built-in workspace, tune confidence/verification/escalation policy, stream every cloud/local stage live via SSE, and compare `Adaptive` vs `Local-Only` vs `Cloud-Only` side-by-side.
- **Traces & Runs**: SQLite-persisted run history with per-call trace waterfall, token/cost breakdown, and request-boundary byte audits (`full_source_bytes_sent`).
- **Economics**: cumulative savings vs counterfactual cloud-only cost with a live local GPU-hour cost slider.
- **Models & Gateway**: one-click probing for Ollama, LM Studio, vLLM, and MLX + SOTA cloud supervisor presets.

### 3. Run from the CLI

```bash
# Run on a built-in multi-document workspace in demo mode:
uv run colmo run --demo --sample incident-postmortem

# Run across your own files or directories:
uv run colmo run "Summarize all SLO breaches and owners" -f ./postmortem.md -f ./metrics.txt

# Compare Adaptive vs Local-Only vs Cloud-Only side-by-side:
uv run colmo run --demo --sample finops-llm-migration --compare

# Inspect connected local runtimes, cloud keys, and persisted run history:
uv run colmo status
uv run colmo history
```

### 4. Use the Python SDK

```python
from colmo import COLMoHarness

harness = COLMoHarness.from_config()  # or COLMoHarness.demo()
result = harness.run_sync(
    "What caused the latency spike and what are the remediation actions?",
    files=["postmortem.md", "remediation.md"],
    mode="adaptive",  # adaptive | static | local_only | cloud_only
)

print(result.answer)
print(f"Citations: {len(result.citations)}")
print(f"Saved {result.economics.estimated_savings_pct:.1f}% vs cloud-only")
```

### 5. Use as a Drop-In OpenAI-Compatible Gateway

Point any OpenAI SDK, agent, or tool at `http://127.0.0.1:8420/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8420/v1", api_key="colmo-local")
resp = client.chat.completions.create(
    model="colmo/adaptive",  # colmo/adaptive | colmo/static | colmo/local | colmo/cloud
    messages=[
        {"role": "system", "content": open("report.md").read()},
        {"role": "user", "content": "Extract key financial risks with exact figures."},
    ],
)
print(resp.choices[0].message.content)
```

### 6. Run with Docker

```bash
docker compose up --build
# Reaches host Ollama/vLLM via http://host.docker.internal:11434/v1
```

## Adaptive Orchestration Loop

```text
User Question + Documents (PDF / Markdown / Code / Text)
  │
  ├─ 1. Cloud Plan (metadata & token counts only — zero source text sent to cloud)
  │       └─ typed extraction subtasks
  │
  ├─ 2. Parallel Local Workers (Ollama / vLLM / LM Studio / MLX)
  │       └─ answer + confidence + verbatim citations
  │
  ├─ 3. Deterministic Citation Gate
  │       └─ validates document ID, chunk locator, and verbatim quote match
  │
  ├─ 4. Adaptive Verify / Retry / Targeted Escalation
  │       ├─ high confidence + valid quote → accept locally ($0 cloud read cost)
  │       ├─ gate failure → bounded local retry with structured feedback
  │       ├─ medium/low confidence → cloud semantic check on bounded excerpt only
  │       └─ unrecoverable / flagged → targeted cloud escalation on failing chunk only
  │
  └─ 5. Cloud Synthesis + SQLite Persistence + Counterfactual Savings Accounting
```

---

## Research Harness & Benchmarks

COLMo also preserves its full reproducible research harness for the underlying
economic question:

> Can scarce cloud-model work supervise token-heavy local inference cheaply
> enough to preserve quality and reduce total cost?

Privacy is not the objective. The primary outcomes are task quality, configured
total cost, cloud communication, latency, and operational failures.

## Research plan

| Document | Purpose |
|---|---|
| [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) | Full 17-section scientific development plan |
| [docs/RELATED_WORK.md](docs/RELATED_WORK.md) | Literature map and one-sentence deltas vs MinionS, PAPILLON, routing |
| [docs/PRE_REGISTRATION.md](docs/PRE_REGISTRATION.md) | Frozen hypotheses H1–H5 and analysis plan |
| [docs/PRE_REGISTRATION_AMENDMENTS.md](docs/PRE_REGISTRATION_AMENDMENTS.md) | Dated corrections and exploratory additions |

Week-2 pilot (seven legacy systems, Domain B, N=20):

```bash
uv run colmo v0-pilot --config configs/experiments/v0-domain-b-pilot.yaml
uv run colmo v0-pilot --config configs/experiments/v0-domain-b-pilot.yaml --dry-run
```

## Current answer

**The implemented static policy is not yet useful.** On a frozen 20-paper
QASPER development diagnostic, it displaced most estimated cloud communication
but retained only 29.3% of a deterministic oracle ceiling's F1. More
importantly, local-only beat static COLMo on quality, configured cost, cloud
units, and latency. That dominance result sets the next engineering target: a
cloud intervention must correct local errors, not merely wrap them in planning
and synthesis calls.

| System | N | F1 | EM | Cloud units | Cost scenario | Mean model latency | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gold-backed deterministic ceiling | 20 | 1.000 | 1.000 | 77,904 | $0.201840 | 0.025 s | 0 |
| Qwen-based local-only | 20 | 0.324 | 0.100 | 0 | $0.095229 | 11.428 s | 0 |
| Static COLMo | 20 | 0.293 | 0.100 | 3,684 | $0.123361 | 12.732 s | 1 |

Static COLMo's paired quality retention is 29.3% (document-clustered 95%
interval: 16.0–44.1%). At the declared $1.50/GPU-hour local rate, configured
cost is 38.9% below the ceiling and the local-compute break-even rate is
$2.61/GPU-hour. These are scenario values, not provider bills: deterministic
cloud calls use reproducible whitespace-token estimates, while the local server
reports its own tokens and measured latency. The ceiling returns gold answers
and is not a live cloud-model baseline.

Read the [full diagnostic](reports/phase2_qasper_qwen_diagnostic_v1.md), the
[machine-readable run](experiments/phase2-qasper-qwen-diagnostic-v1/results.json),
or the [five-page technical report](paper/main.pdf).

The first LFM-only DeepSWE smoke found a tool-format failure. Selecting the
single `bash` tool by name fixed transport reliability, but not coding ability.
On a fresh task, local-only, a 340-token one-shot cloud plan, and 348 tokens of
staged cloud checkpoints all received reward 0 and submitted no patch. Staging
cut cumulative local input 36.3% by resetting context, but did not improve
quality. See the [orchestration diagnostic](reports/deepswe_lfm_cloud_orchestration.md)
and the earlier [tool failure analysis](reports/deepswe_lfm_smoke.md). These
single-task diagnostics are not capability estimates.

## Reproduce the evidence

COLMo supports Python 3.12+ and commits the exact `uv` dependency graph.

```bash
# Locked environment and all local quality gates.
make sync
make check
make build

# Offline deterministic experiment; no credentials or model server.
uv run colmo doctor
uv run colmo phase1-demo
```

The QASPER diagnostic needs the official source release and an
OpenAI-compatible local endpoint. The committed selection manifest rebuilds
the same 20 development questions from 20 distinct papers.

```bash
# Download the official QASPER dev source, verify its hash, and build the pilot.
make qasper-pilot

# Edit local.base_url/model in a copied experiment config when not on the
# author's Tailscale network, then validate before spending GPU time.
uv run colmo doctor \
  --config configs/experiments/phase2-qasper-qwen-diagnostic.yaml \
  --online

# Three paired systems × 20 tasks. One checkpoint is flushed after every cell.
make phase2-qasper

# Recover an interrupted provenance-matched run without repeating completed calls.
make phase2-qasper-resume
```

To exercise the live-cloud construction path, copy an experiment configuration
and replace its `cloud` block. The referenced pricing entry must use token
pricing and should record dated rates appropriate to the selected model:

```yaml
cloud:
  provider: openai
  model: replace-with-pinned-cloud-model
  api_key_env: OPENAI_API_KEY
  pricing_key: cloud_supervisor
```

This enables a live run; it does not turn that run into a frozen or publishable
result. Preserve the paired-task, manifest, and pre-registration controls above.

The first connector surface intentionally supports OpenAI cloud models and
OpenAI-compatible cloud or local endpoints. A third-party transport can
implement the public `ModelClient` contract and be passed to the orchestration
systems directly; automatic provider registration and multi-worker scheduling
are the next framework layer, not part of this tracer bullet.

The author's endpoint requested `qwen36-ultimate` and reported `aeon` in
completion responses. The exact public weight revision and quantization are not
exposed, so model-level reproduction is not claimed. Replace the endpoint and
record the immutable revision for an external run.

## Architecture

```text
normalized Task(question, documents, grading labels)
  │
  ├─ inference view strips grading labels
  │
  ├─ cloud plan(question + document metadata; no source text)
  │    └─ typed extraction routes
  │
  ├─ local extract(selected token-attributed chunks)
  │    └─ answer + confidence + exact evidence citations
  │
  ├─ deterministic citation gate(document, canonical chunk, exact text)
  │
  ├─ cloud synthesis(validated findings + locators only)
  │
  ├─ final locator gate
  │
  └─ failure-inclusive paired evaluation
       ├─ per-task rows and typed call records
       ├─ document-cluster bootstrap intervals
       ├─ local-compute price sensitivity and Pareto status
       ├─ resumable provenance-matched checkpoints
       └─ source/config/data/pricing/lock/prompt manifest
```

In the committed diagnostic, the cloud planner and synthesizer are deterministic
controls and the cloud-only control is an explicit gold-backed ceiling. The run
command can now construct a configured live cloud adapter, but no live-cloud
result is committed or claimed. Reference answers never enter a live delegated
path. A failed timeout, provider call, JSON contract, or citation gate receives
zero quality while retaining measured latency and any provider-reported or
runtime-derived cost. Failed cloud calls without reported token usage are marked
as incomplete cost estimates rather than silently treated as fully observed.

The core interfaces are strict and provider-neutral:

| Interface | Enforced invariant |
|---|---|
| `Task` | Stable document/task IDs; evidence refers to a supplied document; labels stay outside inference views |
| `ModelClient` | Deterministic, cloud, and local adapters return one response contract; failed live attempts retain request, latency, and cost metadata |
| `ModelExecution` | Role/provider configuration selects adapters; pricing, identity, and every generation setting remain consistent across the seam |
| `StaticCOLMoSystem` | Cloud planning cannot read source text; synthesis can use only validated local locators |
| `TraceEvent` / `RunRecord` | Calls, failures, costs, usage, validation, and request fingerprints stay task-attributed |
| `Phase2Checkpoint` | A completed system/task cell is reused only when experiment, config, data, split, pricing, lock, prompt, and package/source identities match |
| `RunManifest` | Commit/dirty source, config, data, split, pricing, lockfile, prompts, and served identities are fingerprinted |

See [architecture](docs/architecture.md), [reproducibility](docs/reproducibility.md),
[evaluation protocol](docs/evaluation_protocol.md), [cost model](docs/cost_model.md),
and the [DeepSWE local-model baseline](docs/deepswe.md).

## Experimental controls

- The QASPER pilot is selected only from the committed development membership;
  validation and frozen-test IDs cannot enter it.
- Selection is seeded and document-diverse, stratifying by answer kind,
  document-length tercile, and evidence count.
- All three systems use identical tasks, labels, decoding settings, failure
  policy, and pricing functions.
- Multi-gold F1/EM retain QASPER answer annotations and unanswerable semantics.
- Primary aggregates include failures and their observed resource use.
- Uncertainty uses 10,000 seeded paired bootstrap resamples clustered by paper.
- Local runtime is repriced at fixed GPU-hour scenarios; cloud units and dollars
  are reported separately.
- Prompts are versioned, packaged into the wheel, and content-hashed.
- The original pre-registration is immutable; corrections are dated in
  [amendments](docs/PRE_REGISTRATION_AMENDMENTS.md).

## Commands

| Command | Network | Purpose |
|---|---|---|
| `make check` | None | Ruff, strict mypy, and pytest |
| `make build` | None | Build wheel and source distribution; prompts must be packaged |
| `uv run colmo doctor` | None | Validate data, split, prompts, and pricing before a run |
| `uv run colmo doctor --config … --online` | Local endpoint | Verify reachability and configured model alias |
| `uv run colmo phase1-demo` | None | Reproduce deterministic paired harness evidence |
| `uv run colmo phase2-run --help` | Configured cloud and local endpoints | Run or resume paired cloud/local/static experiments |
| `make qasper-pilot` | QASPER S3 | Download official source and rebuild the frozen pilot |
| `make phase2-qasper` | Local endpoint | Run the 60-cell QASPER diagnostic |
| `make phase2-lfm-smoke` | Local endpoint | Run the matched five-task lightweight-worker smoke |
| `make deepswe-prepare` | DeepSWE source, Docker, local endpoint | Verify benchmark, runner, model, and context pins |
| `make deepswe-lfm-smoke` | Docker, local endpoint | Run one fixed LFM-only DeepSWE task with the official verifier |
| `make deepswe-lfm-named-tool-smoke` | Docker, local endpoint | Run the separately named schema-constrained tool ablation |
| `make deepswe-lfm-cloud-plan-paired` | Docker, local endpoint | Compare local-only with one sparse cloud plan on one fresh fixed task |
| `make deepswe-lfm-cloud-staged` | Docker, local endpoint | Run three sparse cloud checkpoints with fresh local context and a shared worktree |

There are no notebooks in the evidence path. Tables are generated by tested
Python from JSON/JSONL artifacts. The old seven-system prototype is retained
under `scripts/legacy/` only for historical migration and is not a source of
current claims.

## Artifact contract

Each Phase 2 experiment directory contains:

```text
results.json        aggregate metrics, uncertainty, sensitivity, and raw results
per_task.jsonl      one failure-inclusive row per task × system
run_records.jsonl   validated call events and final records
checkpoints.jsonl   resumable provenance-matched system/task cells
manifest.json       source revision and immutable-input fingerprints
```

The primary diagnostic lives in
`experiments/phase2-qasper-qwen-diagnostic-v1/`. The official QASPER source and
normalized task text are intentionally not committed; their hashes and the
deterministic reconstruction path are.

## Repository map

```text
colmo/
  schemas.py             strict task, citation, trace, and run contracts
  config.py              forbidden-extra YAML models and serving provenance
  harness/model_execution.py
                         configured cloud-supervisor/local-worker assembly
  phase2.py              paired runner, checkpoints, artifacts, failure taxonomy
  statistics.py          document-cluster bootstrap and cost sensitivity
  evaluation_phase2.py   pairing checks, aggregates, Pareto analysis, reports
  systems/static_colmo.py
                         static plan → local evidence → citation gate → synthesis
  harness/adapters/      deterministic and OpenAI-compatible clients
  prompts/               installed, versioned prompt bundles
configs/                 experiments, frozen dataset memberships, pricing scenarios
experiments/             committed machine-readable evidence
reports/                 generated human-readable diagnostics
scripts/                 deterministic dataset tools; isolated legacy entry point
tests/                   contracts, adversarial failures, statistics, resume, E2E
docs/                    architecture, protocol, cost, ADRs, pre-registration
paper/                   evidence-matched TeX source and rendered technical report
```

## Claim boundary

The repository currently establishes that the harness can design, execute,
resume, evaluate, and falsify a local–cloud policy. It does **not** establish
deployment savings, live-cloud parity, semantic citation correctness, privacy,
or generalization beyond this QASPER development diagnostic.

Before a serious external claim, the project still needs a live paired cloud
baseline, immutable public local-model provenance, frozen-output verifier and
escalation ablations, a blinded semantic audit, repeatability trials, and a
second long-document dataset. The frozen QASPER test split should remain
untouched until those gates are met.

No open-source license has been selected yet.
