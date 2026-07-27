# Phase 1–2 evaluation protocol

## Purpose and scope

Phase 1 establishes a reproducible document-QA harness. It tests cloud-only and local-only under the same task representation, prompts where applicable, decoding settings, retry policy, timeout, and grader. It does not establish that delegated COLMo is better than either baseline; static delegation, verification, escalation, routing, ablations, and a frozen-test claim belong to later phases.

The research question is whether cloud-supervised local work can improve the quality–cost trade-off. Privacy is secondary: cloud exposure is measured as source-derived bytes/tokens and literal canaries in cloud-bound requests.

## Dataset and splits

QASPER source version, download checksum, preprocessing version, inclusion rules, task IDs, document IDs, and resulting JSONL SHA-256 must be recorded in a run manifest. The committed `qasper-domain-b-splits-v1.json` manifest freezes document-disjoint development, validation, and test memberships with source, task, and manifest hashes. The five-task Phase 2 GX10 smoke fixture is separate and remains a harness diagnostic, not a frozen evaluation result.

Before tuning any policy, create and commit (or publish as an immutable artifact) document-level development, validation, and test ID lists. Questions from one source paper must not cross splits. Prompts, chunking, retrieval settings, model selection, and thresholds may use development/validation only. The test list is read only for the final evaluation. Reference answers and evidence are grading-only inputs and must not be sent to models or router features.

## Systems and fairness controls

Phase 1 compares cloud-only and local-only. Each system receives the same question, source document, task IDs, answer-format instruction, maximum task budget, timeout, and retry policy. Record unavoidable intrinsic differences, such as provider-specific context limits. A comparison is invalid if task membership, prompt version, grader, or failure treatment differs.

Future delegated conditions must retain the same controls and include static, rule-based, and verified policies before any learned router. Cloud-only counterfactual cost must come from an actual run on the same tasks.

## Required run record

One manifest per invocation must include: run/experiment IDs; commit; UTC start/end; Python and dependency lock hashes; dataset/version/preprocessing/checksums and split-ID hash; config and prompt hashes; model provider, public model revision or immutable endpoint identity, serving engine/version, quantization, context limit, decoding settings, and hardware/power mode; pricing version/date/scenario; seed; and command line.

Each call trace must include parent task/subtask, role and stage, model/provider, start/end or latency, input/output/cached tokens, estimated cost, retries, structured-output validity, acceptance/escalation decision, request-payload hash, and source-derived boundary bytes/tokens. Retain raw payloads only in a protected local audit store when necessary.

Primary analysis is failure-inclusive: timeout, provider failure, parsing failure, and OOM count as unsuccessful task outcomes and retain their observed cost/latency. A completed-case analysis may be reported separately and labeled secondary.

## Quality and analysis

Use QASPER-compatible multi-gold scoring and report answer kind. Do not rely solely on an LLM judge. Later full evaluations add evidence/citation checks and a blinded stratified human or semantic audit.

For a final frozen evaluation, report task count, mean and median where relevant, paired per-task deltas, bootstrap 95% confidence intervals clustered by source document, and operational-failure rates. Clearly separate statistical, practical, and economic significance. Do not make a parity or savings claim from a mock run, a single trial, or a changing task set.

## Reproduction recipe

Use Python 3.12 and `uv` where available, copy the local config template, run deterministic mock mode first, and archive the manifest with JSONL call/run traces. A clean-checkout reproduction is complete only when the released dependency lock, frozen IDs, dataset artifact/checksum, prompts, config, and report generator reproduce the published table.
