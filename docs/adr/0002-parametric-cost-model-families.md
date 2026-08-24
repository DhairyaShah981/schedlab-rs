# ADR 0002 — Several parametric cost-model families, not one equation

Status: accepted (v1)

## Context
The scheduler decides *which* requests run; a cost model decides *how long* a
step takes. The original plan used one linear step-cost equation and asserted
that "relative policy ordering is meaningful even if absolute latency isn't."
That claim is not defensible: an inaccurate batch- or context-scaling term can
reverse which policy wins. A single unvalidated equation silently smuggles in a
strong, untested assumption.

## Decision
Ship **at least three** plausible, structurally different cost families and make
them a first-class sweep dimension:
- `linear` — `base + a·prefill_tokens + b·decode_seqs` (context-free).
- `context_aware` — adds a memory-bandwidth term proportional to total resident
  context and a prefill-attention term; long-context batches cost more.
- `piecewise` — fixed launch overhead + a utilization knee past which extra
  work is superlinear.

Every scheduler conclusion is computed **per family** and then labeled:
- `stable` — the same policy wins under all families;
- `conditional` — the winner depends on the family;
- `inconclusive` — insufficient data / ties.

## Consequences
- The project's headline is honest: it reports *where* a conclusion is robust to
  cost-model assumptions and *where* it is not, instead of pretending one
  equation is truth.
- This is exactly the machinery v2 upgrades: GPU calibration replaces the
  parametric families with a fitted model, and `conditional` conclusions are the
  ones most worth validating on real hardware.
