# LFM 2.6B DeepSWE smoke result

> One fixed task is an infrastructure and failure-mode diagnostic, not an
> estimate of benchmark solve rate or evidence of SOTA parity.

## Result

| Field | Value |
|---|---:|
| Task | `mashumaro-flattened-dataclass-fields` |
| Official binary reward | **0** |
| Feature tests (fail-to-pass) | 0 / 66 |
| Regression tests (pass-to-pass) | 30,014 / 30,014 |
| Agent steps recorded by Pier | 14 |
| Model calls | 18 |
| Cumulative input tokens | 110,113 |
| Output tokens | 4,416 |
| Pier peak prompt context | 10,132 tokens |
| Summarizations | None |
| Model cost reported | None (local endpoint) |

The official verifier completed without an infrastructure exception. The
agent inspected the repository but submitted no patch. After its last valid
bash call, LFM returned three consecutive responses without a tool call and
mini-swe-agent terminated with `RepeatedFormatError`. The verifier therefore
graded the pristine base state. All regression tests passed, while every new
flattening test failed.

The 128K context limit was not approached: peak prompt context was 10,132
tokens (7.9% of the advertised window). This failure is about agent-format
reliability and task execution, not context exhaustion. The high `partial`
metric emitted by the verifier (0.9978) is dominated by the 30,014 unchanged
regression tests and must not be presented as task success; binary reward is
the primary outcome.

## Runtime decomposition

| Phase | Wall time |
|---|---:|
| Environment/image setup | 7m 09s |
| Agent setup | <1s |
| Agent execution | 3m 32s |
| Official verifier | 15m 13s |
| End-to-end trial | 26m 05s |

DeepSWE's pinned task image is AMD64-only and this Spark is ARM64. QEMU
emulation therefore dominated end-to-end time: the model loop was only 13.5%
of trial wall time. Full cost/latency comparisons should use an x86 Docker
worker or report model time separately from emulation overhead.

## Reproduce

```bash
docker run --privileged --rm tonistiigi/binfmt --install amd64
make deepswe-prepare
make deepswe-lfm-smoke
docker run --privileged --rm tonistiigi/binfmt --uninstall qemu-x86_64
```

The run used the frozen inputs and context policy in
[`docs/deepswe.md`](../docs/deepswe.md). Local raw artifacts are under
`results/deepswe/deepswe-lfm2.5-2.6b-smoke-v1/`; this directory is ignored by
Git because it contains bulky runner logs and trajectories.

## Next diagnostic

Before scaling this baseline, run a small predeclared set spanning task
complexity and add failure categories for no patch, format failure, context
overflow, timeout, test regression, and incorrect patch. Keep the stock agent
arm as the capability baseline. Any tool-call repair, constrained decoding, or
history compaction should be a separately named ablation so an orchestration
gain is not conflated with a changed local-agent protocol.

## Named-bash tool reliability ablation

Inspection of the raw format failures showed that LFM intended to use bash but
emitted literal LFM tool markers around quote-heavy multiline commands. vLLM's
`lfm2` parser returned `tool_calls: null`, so mini-swe-agent classified them as
missing tool calls.

The captured-context replay in `scripts/replay_deepswe_tool_calls.py` exercised
all four failure points three times per arm:

| Tool policy | Valid bash calls |
|---|---:|
| Stock `auto` | 5 / 12 (41.7%) |
| Named `bash` function | 12 / 12 (100%) |

The same DeepSWE task was then launched with only named-bash selection added.
It passed the original failure point and produced no format errors. However,
it repeatedly explored the same files and initially treated
`DataClassDictMixin` as a decorator. It eventually created a scratch
reproduction and a backup file but made no tracked source change. The run was
stopped after the diagnostic threshold rather than spending the full 90-minute
agent allowance:

| Field | Named-bash diagnostic |
|---|---:|
| Pier-recorded agent steps | 37 |
| Tool-format failures | 0 |
| Cumulative input tokens | 387,628 |
| Output tokens | 31,499 |
| Peak prompt context | 12,958 |
| Agent execution before cancellation | 21m 40s |
| Tracked source changes | 0 |
| Official verifier score | Not run |

This is a cancelled diagnostic, not a scored task. Named tool choice fixes the
observed serialization failure but does not solve planning, repetition, or
coding capability. It also permits long generations that reach the output cap,
so the next arm needs a repeated-action guard and a smaller reasoning/output
budget in addition to schema-constrained tool calls.
