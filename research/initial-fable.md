# COLMo — Initial Fable / Project Context

## Origin idea

A frontier cloud model supervises work but delegates most token volume to a locally hosted model that holds private context (documents, code, PII). The cloud model never sees raw private data — only structured subtask specs and filtered worker outputs. An independent verification loop (schema → evidence → spot-check) gates acceptance, with retry/escalation before synthesis.

## Deployment target (local workers)

Local inference runs on **NVIDIA DGX Spark** (Grace Blackwell, unified memory). Candidate worker models:

| Model | Notes |
|-------|-------|
| **Qwen3-27B** (dense) | Strong reasoning; fits DGX Spark memory budget |
| **Qwen3-35B-A3B** (MoE, ~3B active) | Higher capacity per FLOP; good cost/latency tradeoff |

Serving stack: **vLLM** or **Ollama** with OpenAI-compatible API on the Spark node. Cloud supervisor via OpenAI / Anthropic API.

> The original plan assumed 3–8B on-device models (MinionS regime). DGX Spark enables **27B-class local workers**, which likely narrows the quality gap with frontier models and shifts the paper's emphasis toward **verification in multi-step workflows** and **measured privacy exposure** rather than pure cost arbitrage on tiny models.

## Positioning

- **MinionS** (ICML 2025): cloud-decompose / local-execute / cloud-aggregate — no verifier gate.
- **PAPILLON** (NAACL 2025): single-turn privacy-conscious delegation with prompt optimization.
- **COLMo**: empirical study of **verifier-gated delegation** in multi-step agentic workflows, with canary-measured privacy as the distinguishing axis vs cloud-mini-worker controls.

## First experiment

Domain B doc-QA pilot (N=20): COLMo v0 vs cloud-only, local-only, naive-preprocess, cloud-mini-workers, no-verifier ablation.
