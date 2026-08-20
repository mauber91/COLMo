# ADR 0002: Configuration-driven model execution seam

**Status:** Accepted  
**Date:** 2026-08-19

## Context

Phase 2 exposed a provider-neutral `ModelClient`, but its composition root always
constructed a deterministic cloud supervisor. The cloud provider configuration
therefore described intent without controlling execution. Generation settings
also had two public representations, making the natural config-to-adapter path
invalid.

## Decision

Use one asynchronous `ModelClient` contract for cloud and local inference and one
canonical `GenerationConfig` from configuration through invocation. Add a small
`ModelExecution` assembly module that resolves the current supervisor and worker
roles before inference, validates provider identity and pricing, and constructs
the matching OpenAI or OpenAI-compatible adapter.

Deterministic and mock adapters must be injected explicitly. Live evidence
assembly fails closed when configuration would silently substitute a mock or
replay cached inference. The existing static orchestration policy remains a
caller of this seam; this decision does not introduce a learned router or a
general model catalog.

## Consequences

- Phase 2 now honors configured cloud providers instead of always substituting a
  gold-backed control.
- Connector authors have one generation, response, identity, and cost contract.
- Token and GPU-runtime prices are checked against the referenced pricing
  scenario before a run starts.
- The synchronous Phase 1 interface remains isolated for reproducibility.
- Additional providers can be added behind the same seam; a public registration
  mechanism is deferred until a third transport demonstrates its needed shape.

## Alternatives considered

A minimal executor returning a new outcome and event type would have made failure
accounting very deep, but required rewriting the current systems before proving a
real endpoint path. A named model catalog with capability negotiation would have
been more flexible, but would introduce policy before there are enough providers
to justify it. Hard-coding only a cloud-supervisor/local-worker constructor fits
the present experiment but would freeze topology into transport construction.
The chosen seam keeps the two current roles small while preserving `ModelClient`
as the reusable interface.
