# DeepSWE local-model baseline

This benchmark answers a narrower question than COLMo's QASPER experiment:
can a local model operate a stock coding-agent loop on repository-scale tasks?
It is the capability baseline required before testing cloud orchestration.

## Frozen inputs

| Component | Pin |
|---|---|
| DeepSWE tasks | `435ee89ec2f2e2289f33b0da4f992f0b7b7266b9` (113 tasks) |
| Pier runner | `datacurve-pier==0.3.0` |
| mini-swe-agent | `2.4.6` |
| Model alias | `lfm2.5-2.6b` |
| Endpoint context limit | 128,000 tokens, verified from `/v1/models` |

`configs/deepswe/benchmark.json` is the machine-readable benchmark pin.
`scripts/prepare_deepswe.py` verifies the exact task count, Docker daemon,
served model alias, and advertised context limit before a run.

## Context-window policy

The LFM-only baseline deliberately uses mini-swe-agent's stock linear history:

- no summarization or hidden compaction;
- command observations are truncated with the stock 10,000-character
  head/tail policy;
- generation reserves at most 4,096 tokens;
- a context-window exception is a recorded task failure, not a retry with a
  different history.

This makes the first result comparable and falsifiable. A later compaction arm
should be named and reported separately because compaction changes the agent,
not merely its serving configuration. Report both cumulative input tokens and
peak per-call context; cumulative tokens can greatly exceed the 128K window
without any individual request overflowing it.

## Reproduce on the Spark

The pinned task image is AMD64-only while the Spark is ARM64. Register temporary
QEMU emulation before the run:

```bash
docker run --privileged --rm tonistiigi/binfmt --install amd64
make deepswe-prepare
make deepswe-lfm-smoke
```

Pier's stock bootstrap downloads an x86 `uv` executable that segfaults under
this QEMU path. `benchmarks.deepswe.pip_mini_swe_agent:PipMiniSweAgent` changes
only the package installation step to Python `venv` plus pip; the agent class,
prompt, tool loop, task container, and verifier remain stock. The first image
build is slow under emulation but is cached for later trials.

Remove the temporary registration when no benchmark is running:

```bash
docker run --privileged --rm tonistiigi/binfmt --uninstall qemu-x86_64
```

The smoke config fixes one named task rather than depending on filesystem or
random iteration order. A publishable baseline should run all 113 tasks (or a
predeclared frozen subset), retain every failure, and report solve rate with a
task bootstrap interval plus wall time, tokens, local energy/runtime cost, and
failure taxonomy.

### Tool reliability ablation

`make deepswe-lfm-named-tool-smoke` runs the same fixed task with the single
`bash` function selected by name. This is an ablation, not the local-only
baseline. Before an expensive container run, replay captured format-failure
contexts directly against the endpoint:

```bash
uv run python scripts/replay_deepswe_tool_calls.py \
  results/deepswe/deepswe-lfm2.5-2.6b-smoke-v1/*/agent/mini-swe-agent.trajectory.json \
  --repetitions 3
```

The replay exits nonzero unless every named-bash response contains one valid,
JSON-decodable bash call. Stock-auto results remain observational and provide
the comparison rate.

## Sparse cloud-orchestration arms

The paired and staged diagnostics use the fresh fixed task
`geo-shapeindex-serialization` and the schema-constrained named `bash` tool:

```bash
# Same 50-call local policy: no plan versus one 340-token cloud-authored plan.
make deepswe-lfm-cloud-plan-paired

# Three autonomous 18-call phases on one worktree. Conversation history resets
# at the 348-token cloud-authored reconnaissance/implementation/integration
# checkpoints.
make deepswe-lfm-cloud-staged
```

The staged adapter copies each phase trajectory, atomically replaces Pier's
root-owned bind-mount log, concatenates usage for accounting, and leaves the
official artifact collection and verifier unchanged. A failed merger run is an
infrastructure error and must not be reported as a model score.

The completed comparison is in
[`reports/deepswe_lfm_cloud_orchestration.md`](../reports/deepswe_lfm_cloud_orchestration.md).
Sparse guidance reduced cumulative local input but did not produce a patch or
pass a new test. The next experiment should delegate bounded repository-mapping
and diagnosis artifacts to the local model while reserving synthesis and one
diff review for the cloud model.
