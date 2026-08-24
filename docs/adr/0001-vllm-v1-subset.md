# ADR 0001 — Model the vLLM V1 scheduling subset, not Orca/V0

Status: accepted (v1)

## Context
LLM serving simulators can target very different mechanism semantics. The
original scoping of this project modeled the older Orca/vLLM-V0 world: a hard
prefill/decode phase split and GPU↔CPU KV **swapping** on preemption. Current
vLLM (V1, 2025) changed these primitives, and a scheduler lab that claims
relevance must model the primitives real deployments actually run.

## Decision
Model the V1 subset:
- **Unified per-iteration token budget** (`max_num_batched_tokens`): each step
  allocates a token budget across requests as `{id: tokens}` with no hard
  phase split.
- **Chunked prefill on by default**: decodes are scheduled first, then the
  remaining budget schedules (chunked) prefills. A long prefill is split across
  steps.
- **Recompute preemption**: a preempted request drops its KV and is
  re-prefilled later (prompt **plus** already-generated tokens). No CPU swap.
- **Watermark** of reserved-free KV gating admission.

Explicitly out of the v1 subset: CPU swap, multi-GPU / TP / PP, prefill-decode
disaggregation, prefix sharing, speculative decoding, LoRA/multimodal.

## Consequences
- The mechanism is faithful to how V1 batches work and how it reclaims memory.
- Recompute cost is modeled as re-prefilling `prompt + generated`, which is the
  real cost of dropping KV — this makes preemption genuinely expensive and
  policy-relevant.
- Dropping swap removes a whole (now-legacy) code path and a class of misleading
  results.
