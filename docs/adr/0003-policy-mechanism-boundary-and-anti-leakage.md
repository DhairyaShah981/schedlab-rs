# ADR 0003 — Hard policy/mechanism boundary + type-enforced anti-leakage

Status: accepted (v1)

## Context
The experiment asks how policies behave under *output-length prediction error*.
That question is only valid if a deployable policy cannot see the true output
length — otherwise it is accidentally cheating, and any "SRPT wins" result is
meaningless. It also matters that policies do not quietly reimplement mechanism
concerns (KV admission, preemption), because then "the policy" and "the engine"
are entangled and comparisons are unfair.

## Decision
- **Mechanism** (`mechanism.rs`) owns the token budget, `max_num_seqs`, paged-KV
  admission + watermark, chunked-prefill chunking, and recompute preemption. It
  turns a priority ranking into a KV-feasible batch plan.
- **Policy** (`policy.rs`) only *ranks* eligible requests. It cannot allocate KV
  or preempt.
- **Anti-leakage** is enforced by the type system: `Request::actual_output_len`
  is a private field. Policies receive only `PolicyView`, which structurally has
  no true-length field. The `oracle_srpt` baseline is the sole exception and is
  fed true remaining length by the engine through a dedicated hook that
  deployable policies leave as a no-op.

## Consequences
- "Policies cannot see the future" is a compile-time guarantee plus a property
  test, not a convention someone can accidentally violate.
- Oracle is an explicit upper bound (best any predictor could do), not a
  deployable policy — and the regret-vs-oracle metric is therefore meaningful.
- New policies are cheap to add and automatically fair, because they share the
  exact same mechanism.
