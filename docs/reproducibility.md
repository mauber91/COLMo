# Reproducibility

## Environment

- Supported runtime: Python 3.12+
- Resolver/runner: `uv`
- Exact dependency graph: committed `uv.lock`
- CI: frozen sync, Ruff, strict mypy, pytest, deterministic Phase 1 run, wheel
  and source-distribution build

```bash
uv sync --frozen --extra dev --python 3.12
make check
make build
```

## Preflight

The offline doctor validates dataset/split paths, packaged prompt assets, and
pricing keys. Online mode also queries the OpenAI-compatible `/models` endpoint
and verifies that the configured alias is present.

```bash
uv run colmo doctor
uv run colmo doctor \
  --config configs/experiments/phase2-qasper-qwen-diagnostic.yaml \
  --online
```

It reads the environment-variable *name* used for authentication but never
serializes its value.

## Run manifest

Every experiment writes `manifest.json` with:

- parent Git commit, dirty-state flag, and a SHA-256 of source-only changes;
- Python/platform identity;
- command and selected systems;
- SHA-256 fingerprints for config, pricing, dataset, optional split manifest,
  and `uv.lock`;
- prompt version and path-independent prompt-bundle hash;
- validated, secret-free configuration;
- configured and provider-reported model identities.

The dirty-source hash includes tracked diffs and untracked source files under
`colmo/`, `scripts/`, and `configs/`, plus `pyproject.toml` and `uv.lock`. It
intentionally excludes reports and experiment outputs so rerunning an
experiment does not change the identity of the code that produced it.
Installed `colmo` package contents are always folded into the same source-state
hash, including when execution occurs outside Git or inside an unrelated Git
checkout.

`created_at` records the invocation and is intentionally non-deterministic.
Scientific outputs from Phase 1 are deterministic independently of that field.

## Artifact invariants

- `per_task.jsonl` has one primary-analysis row per task × system.
- `run_records.jsonl` validates against `RunRecord` and retains failed calls.
- `checkpoints.jsonl` contains one provenance-matched cell per completed
  `(system, task)` and supports `--resume` without repeating completed calls.
  Pricing, split-manifest, dependency-lock, prompt-bundle, installed-package,
  and dirty-source identities must still match.
- Aggregation rejects unmatched paired task sets and duplicates.
- Aggregation rejects mixed provider-reported identities for a configured model
  role; an unreported identity remains unknown rather than becoming the alias.
- Prompt assets ship in the built wheel; execution does not depend on the
  checkout working directory.
- Phase 2 live-evidence assembly rejects dry-run substitution and response
  caches; deterministic controls must be configured and injected explicitly.
- Local inference cost is explicit even when the hardware is already owned.
- Paired intervals use seeded document-cluster resampling; cost sensitivity
  reprices recorded local model latency without changing cloud charges.

## Dataset controls

The QASPER split builder assigns complete documents—not individual questions—to
development, validation, and test. The manifest stores task/document IDs and
hashes. Frozen test access requires an explicit opt-in through `TaskLoader`.
Reference answers and evidence are removed from inference views.

The development-diagnostic builder reads the official QASPER JSON, admits only
IDs in the development membership, selects at most one question per paper, and
round-robins answer-kind/document-length/evidence-count strata. Its manifest
fingerprints the official source and the parent split; rebuilding is:

```bash
make qasper-pilot
```

## What is still required for external reproduction

The current Qwen diagnostic records the served identity, serving engine,
declared context limit, and DGX Spark hardware, but the endpoint does not expose
the public repository/revision, quantization, or power mode. A publishable run
must fill those fields and separate measured electricity, hardware
amortization, and cloud-equivalent cost. The Tailscale URL must be replaced by
another OpenAI-compatible deployment outside the author's network.

The diagnostic cloud condition is also not externally reproducible as a model
claim: it is a deterministic gold-backed ceiling with whitespace-token
estimates. A live comparison requires a provider-reported model revision,
tokens, latency, and pricing snapshot on the identical frozen tasks.
