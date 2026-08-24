---
title: "When does shortest-job-first stop winning in an LLM scheduler model?"
date: 2026-08-23
tags: [llm-infra, scheduling, rust, simulation, vllm]
---

# When does shortest-job-first stop winning in an LLM scheduler model?

"Just run the shortest job first" is the folk wisdom of scheduling. For LLM
inference it's seductive: if you knew each request would emit 12 tokens vs 2,000,
you'd obviously serve the short ones first and keep tail latency down. Real
schedulers can't know that — output length is unknown until you generate it — so
the honest question is:

1. How much does shortest-remaining-work actually help once you can only *predict*
   the output length, badly?
2. And is "SRPT wins" even a real conclusion, or an artifact of the cost model
   you assumed for the GPU?

I built [`schedlab-rs`](https://github.com/DhairyaShah981/schedlab-rs), a
deterministic discrete-event simulator of a **vLLM-V1-style scheduler and paged-KV
memory manager** in Rust, to answer both — and to be honest about the second one,
which most toy simulators quietly ignore.

## The setup, briefly

The simulator models the primitives current vLLM (V1) actually runs: a unified
per-iteration token budget, chunked prefill (decodes first, remaining budget
chunks pending prefills), paged-KV block accounting with an admission watermark,
and **recompute** preemption — a preempted request drops its KV and re-prefills
`prompt + already-generated` tokens later. No CPU swap; that's the old world.

Two design decisions make the experiment trustworthy:

- **Policy vs mechanism are separated, hard.** A policy only *ranks* requests.
  The mechanism owns KV admission, chunking, and preemption. So every policy runs
  on the identical serving machinery and comparisons are fair.
- **The true output length is a private field.** Deployable policies see only a
  `PolicyView` that structurally cannot carry the truth — they get a *noisy
  prediction* instead. Only an `oracle` baseline sees the real remaining length,
  as an upper bound. This is enforced by Rust's type system plus a property test,
  not by good intentions. Without it, "SRPT wins" is just the scheduler cheating
  by peeking at the future.

The GPU forward pass is a *pluggable* cost model. And crucially, I don't ship one
cost model — I ship three structurally different ones (context-free linear, a
context-aware memory-bandwidth model, and a piecewise model with a utilization
knee) and report every conclusion across all of them.

## Result 1: prediction error barely dents SRPT

Sweeping 1,620 configurations (workloads × arrival rates × prediction-error
levels × cost families × seeds), the mean **goodput regret vs the oracle** is:

| policy | mean regret vs oracle |
|---|---|
| FCFS | 0.358 |
| **noisy-SRPT** | **0.012** |

Predicted-shortest-work recovers ~97% of a *perfect* oracle's SLO goodput while
only ever seeing a noisy prediction — and it stays robust as I crank the
prediction noise up to lognormal σ = 1.0. The intuition: SRPT's value is mostly in
*not* head-of-line-blocking a 2,000-token generation behind which everything else
starves. You don't need an accurate length estimate for that; you just need to not
get the ordering catastrophically wrong, and even noisy predictions clear that bar.

## Result 2: whether SRPT wins depends on the cost model you believed

Here's the part a single-equation simulator would hide. For each (workload, load)
scenario I asked: *does the same policy win under all three cost families?*

- **29 of 45 scenarios: stable.** The winner is the same regardless of cost model
  — a conclusion you can actually lean on.
- **16 of 45 scenarios: conditional.** The winner *flips* depending on which cost
  model you assume.

![rank stability](../../results/rank_stability.png)

The pattern is intuitive once you see it. At very low load, everybody meets their
SLOs, so FCFS "wins" trivially and it's stable. At solid moderate-to-high load,
SRPT's anti-starvation win shows up under every cost model — stable again. It's the
*transition* region, and cases with heavy prediction error, where the answer
becomes "it depends": the context-aware model (which makes long-context batches
more expensive) rewards SRPT's bias toward short requests more than the linear
model does, so they disagree about the winner.

If I'd shipped only the linear cost model — the one most toy simulators use — I'd
have confidently reported the wrong answer in a third of the regimes.

## Why I'm not claiming this holds on a real GPU

Because I haven't earned that claim yet. The cost models are *plausible*, not
*measured*. So v1 explicitly makes no statement about real hardware latency or
real-system policy superiority. What it does claim is narrower and defensible:
here is a faithful V1-mechanism simulator, and here is exactly where scheduler
conclusions are robust to cost-model assumptions and where they aren't.

That labeling is also the roadmap. The `conditional` cells are precisely the ones
worth spending GPU hours on: v2 calibrates the cost model against real vLLM
profiles and checks whether the simulated rankings survive on held-out workloads.
A negative result there is more interesting than pretending v1 already had the
answer.

## Takeaways

- Predicted-SRPT is worth it for LLM serving even with bad predictions — the win
  is structural, not precision-dependent.
- "Policy X wins" is often a statement about your cost model, not about
  scheduling. Report conclusions across cost-model families or don't trust them.
- Enforce "the scheduler can't see the future" in the type system. If it's a
  convention, someone will break it and your results will quietly become fiction.

Code, tests, and a one-command reproduction:
[github.com/DhairyaShah981/schedlab-rs](https://github.com/DhairyaShah981/schedlab-rs).
