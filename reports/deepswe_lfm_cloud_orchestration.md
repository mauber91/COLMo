# LFM DeepSWE cloud-orchestration diagnostic

## Result

Sparse cloud guidance did not improve task quality. On the fixed
`geo-shapeindex-serialization` task, LFM 2.6B submitted no patch in the
local-only, one-shot-plan, or three-checkpoint arm. Every official run scored
0/24 fail-to-pass tests and 599/599 pass-to-pass tests, for binary reward 0.

This was not an inference timeout or a tool-format failure. The endpoint
returned all 50 calls in each paired arm and all 54 calls in the staged arm.
With the `bash` tool selected by name, the model repeatedly inspected source
but did not convert its findings into a tracked implementation.

## Design

The task, model, seed, temperature, output limit, runner, container, and
verifier were fixed. The task was selected before opening its hidden tests or
reference solution. The earlier Mashumaro task was excluded because a broad
diagnostic inspection had exposed hidden-test and partial-oracle material.

| Arm | Cloud intervention | Local call budget |
|---|---|---:|
| Local-only | None | 50 |
| One-shot plan | One implementation plan before the run | 50 |
| Staged checkpoints | Reconnaissance, implementation, and integration prompts; fresh local context, shared worktree | 3 × 18 |

The interventions were intentionally sparse. The one-shot plan added 340 LFM
prompt tokens. Across the staged prompts, cloud-authored text added 348 LFM
prompt tokens beyond the repeated task instruction. These counts describe
text delivered to the local endpoint, not the cloud model's private reasoning
tokens or a provider bill.

All arms used mini-swe-agent 2.4.6 through Pier 0.3.0, deterministic decoding,
1,536 maximum generated tokens per call, and a schema-constrained named
`bash` tool. The staged arm preserved the worktree but reset conversation
history at each cloud checkpoint.

## Official results

| Arm | API calls | Cumulative local input | Local output | Peak call input | Patch | F2P | P2P | Reward |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Local-only | 50 | 856,764 | 21,268 | 26,968 | No | 0/24 | 599/599 | 0 |
| One-shot plan | 50 | 863,224 | 14,811 | 24,803 | No | 0/24 | 599/599 | 0 |
| Staged checkpoints | 54 | 546,063 | 13,619 | 19,313 | No | 0/24 | 599/599 | 0 |

Staging reduced cumulative local input by 36.3% relative to local-only because
each phase received a fresh context. That efficiency gain had no value on this
task because functional quality remained zero. The staged job took 15m49s
including setup and the official verifier on ARM64-to-AMD64 emulation.

An earlier staged job, `deepswe-geo-lfm-staged-cloud-v1`, completed its model
phases but failed while merging a root-owned trajectory file. It has no
verifier result and is classified as an infrastructure error, not a score. The
atomic-replacement fix is regression-tested; the table reports the clean `v2`
rerun only.

## Interpretation and next test

The present evidence rejects the hypothesis that a short plan or sparse phase
reminders are sufficient to make LFM 2.6B solve this repository-scale task.
The context window was not the constraint: peak input was below 27K of the
advertised 128K. Tool transport was not the constraint either. The observed
failure was action selection and long-horizon execution: the model continued
broad inspection after explicit edit and integration boundaries and produced
no submission.

This single task is not a capability estimate, and there is not yet a matched
SOTA-only run, so it cannot establish quality parity or dollar savings. The
next defensible comparison should test **bounded delegation**, not more textual
coaching:

1. A cloud model chooses two or three narrow products such as a repository
   map, serialization-invariant inventory, or failing-test diagnosis.
2. LFM works autonomously on each product with a hard call budget and returns
   a compact artifact, not ownership of the entire patch.
3. The cloud model performs one synthesis/edit pass and at most one diff-review
   pass, with an explicit escalation budget.
4. Compare against the same cloud model solving alone using official reward,
   cloud input/output tokens, local tokens and runtime, wall time, failure
   taxonomy, and total configured cost.

That design spends scarce cloud tokens at architectural and verification
boundaries while assigning token-heavy repository reading and test diagnosis
to the effectively free local model.
