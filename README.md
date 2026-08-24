# schedlab-rs

**When does shortest-job-first actually win in an LLM inference scheduler — and how much does that answer depend on the cost model you assumed?**

`schedlab-rs` is a deterministic, discrete-event simulator of a **vLLM-V1-style
scheduler + paged-KV memory manager**, written in Rust. The GPU forward pass is
a *pluggable* cost model, so the entire project is the scheduler and a rigorous
experiment around it.

> ### The one result to take away
> Across a 1,620-run grid (3 workloads × 5 arrival rates × 3 prediction-error
> levels × 3 cost-model families × 3 seeds × 4 policies), a
> **predicted-shortest-remaining-work** policy that only ever sees a *noisy*
> output-length prediction recovers almost all of a perfect oracle's benefit:
> mean goodput regret vs oracle is **0.012 for noisy-SRPT vs 0.358 for FCFS**,
> and it stays small even at lognormal prediction-error σ = 1.0.
>
> **But that win is not universal.** Of 45 (workload, load) scenarios, the
> *winning policy is stable across all three cost-model families in only 29;
> in 16 it flips depending on which cost model you believe.* At low load
> everyone meets SLOs so FCFS "wins" trivially; at moderate/high load SRPT wins;
> in between, the verdict is cost-model-dependent — which is exactly the kind of
> conclusion a single-equation simulator would report as fact.

![rank stability across cost families](results/rank_stability.png)

*Green = the same policy wins under all three cost families (a robust
conclusion). Orange = the winner depends on the cost model (a conclusion you
should not trust without hardware calibration).*

![regret vs prediction error](results/regret_vs_sigma.png)

### Fairness: noisy-neighbor isolation

With four tenants where tenant 0 is an aggressor sending 55% of the load, the
tenant-blind policies and the fairness policy diverge sharply under overload. At
the knee (≈14–20 req/s) **FCFS lets the aggressor's flood collapse every tenant
to ~0% goodput**, while **VTC throttles the aggressor to protect the three
well-behaved tenants (52–78% goodput)**. SRPT is tenant-blind and sits in
between. At extreme overload even isolation can't fully save the victims —
an honest limit, not hidden.

![noisy-neighbor isolation](results/fairness.png)

### Do the findings hold on a real trace?

Re-running the study on the **Azure LLM Inference trace** (19,366 real requests,
~1,155-token mean prompt — 4.5× heavier than the synthetic default) reproduces
the headline result: **predicted-SRPT regret is 0.016 vs the oracle** (FCFS
0.176), i.e. it still captures ~98% of the oracle's goodput on real data. And
the cost-model dependence persists — **8 of 10 scenarios are stable, 2 are
conditional**, and the conditional cells land exactly where prediction error
meets the load knee (rps 1–1.5, σ=0.8), the same signature seen on synthetic
workloads. The prompt-heavy trace also has a much lower capacity knee (~1 req/s
vs ~10), which the sweep rescales to automatically.

![real-trace goodput vs load](results/trace_goodput_vs_load.png)
![real-trace rank stability](results/trace_rank_stability.png)

(Study plots carry 95% confidence-interval bands across seeds, using Student-t
for the small seed count and common random numbers across policies.)

---

## Staged claims (please read before judging)

This project is deliberately shipped in two stages so the strength of the claim
always matches the evidence.

- **v1 (this repo, no GPU):** a rigorously tested, vLLM-V1-mechanism scheduler
  lab. It answers *"across plausible cost-model families, where are scheduler
  rankings stable, and where are they too model-sensitive to trust?"* It makes
  **no claim about real hardware latency** and does **not** assert that a policy
  wins on a real GPU. Every conclusion is labeled `stable` / `conditional` /
  `inconclusive` with respect to its cost-model family.
- **v2 (roadmap, needs GPU hours):** calibrate the cost model against real vLLM
  profiles and test whether the simulated rankings survive on held-out
  workloads. The **full loop ships wired in v1** — profile real vLLM with
  [`scripts/profile_vllm.py`](scripts/profile_vllm.py), fit with
  [`scripts/calibrate.py`](scripts/calibrate.py), and drop the result straight
  into the engine (`schedlab run --calibrated model.json ...`). Only the GPU run
  is hardware-gated, and it is deliberately **not faked**. Step-by-step cloud-GPU
  and local instructions are in [`docs/gpu-runbook.md`](docs/gpu-runbook.md); the
  rationale is in [`docs/adr/0005`](docs/adr/0005-v2-calibration-and-validation.md).

  ```bash
  # dry run (no GPU): proves the fit -> model.json -> sim loop works end-to-end
  python3 scripts/calibrate.py --synthetic --out results/model.json
  cargo run --release -- run --calibrated results/model.json --policy noisy_srpt --rps 20

  # on a GPU box: profile real vLLM -> fit -> run the sim on measured coefficients
  python3 scripts/profile_vllm.py --model Qwen/Qwen2.5-0.5B-Instruct --out profiles/profile.csv
  python3 scripts/calibrate.py --profile profiles/profile.csv --out results/model.json
  ```

## Why not [Vidur](https://github.com/microsoft/vidur)?

Vidur (MLSys 2024) is a real, calibrated, GPU-light, high-fidelity LLM inference
simulator with pluggable schedulers and a config-search tool. It is excellent
and this project does not compete with it.

- **Purpose.** Vidur answers *"what deployment config is cheapest for this
  SLO?"* schedlab-rs answers *"when do scheduler-policy rankings survive
  prediction error, and how much do those rankings depend on the cost model?"*
- **Method.** Vidur's fidelity comes from GPU profiling + learned predictors.
  schedlab-rs v1 is deliberately, transparently **parametric** and reports every
  conclusion across several cost-model families; v2 adds calibration.
- **Shape.** Vidur is a framework. schedlab-rs is a focused falsification study
  plus a Rust-first, type-enforced policy/mechanism boundary and anti-leakage
  design.

## Quickstart

```bash
# 1. correctness: hand-computed golden traces + property tests
cargo test --release

# 2. cost-model self-checks (monotonicity / dimensional sanity)
cargo run --release -- check

# 3. one simulation
cargo run --release -- run --policy noisy_srpt --family context_aware --rps 20 --pred-sigma 0.5

# 4. the whole study (deterministic) + rank-stability summary
cargo run --release -- sweep --quick --out results/study_quick.csv   # <2 min
cargo run --release -- sweep         --out results/study.csv         # full grid (~8 min)

# 4b. the multi-tenant fairness study (noisy-neighbor isolation)
cargo run --release -- fairness --out results/fairness.csv

# 4c. the same study on a REAL trace (Azure LLM inference), swept across load
python3 scripts/fetch_trace.py --out traces/azure_llm_conv.csv
cargo run --release -- sweep --trace-file traces/azure_llm_conv.csv --out results/trace_study.csv

# 5. figures (needs matplotlib) — study plots carry 95% CI bands across seeds
python3 scripts/plot.py results/study.csv results/
python3 scripts/plot.py results/trace_study.csv results/   # -> trace_*.png

# or just:
./scripts/reproduce.sh          # quick, end-to-end
./scripts/reproduce.sh full     # full grid
```

## What it models (vLLM V1 subset)

- **Unified per-iteration token budget** (`max_num_batched_tokens`); no hard
  prefill/decode phase split.
- **Chunked prefill on by default**: decodes scheduled first, remaining budget
  chunks pending prefills.
- **Paged KV** block accounting with an admission **watermark** (PagedAttention,
  indices not pointers).
- **Recompute preemption** (not CPU swap): a preempted request drops its KV and
  re-prefills `prompt + already-generated` tokens on resume.
- **Continuous batching**: the batch is re-decided every step.

Deliberately out of v1: CPU swap, multi-GPU/TP/PP, prefill-decode
disaggregation, prefix sharing, speculative decoding, LoRA/multimodal. See
[`docs/adr/0001`](docs/adr/0001-vllm-v1-subset.md).

## Architecture — the boundary that makes the experiment valid

```
Trace (arrivals, ACTUAL lengths, tenant, SLO)
   │
   ▼
Request state machine ──► PolicyView (ESTIMATES ONLY — no true length)
   │                          │
   │                          ▼
   │                 Policy: rank / score requests
   │                          │
   ▼                          ▼
Common mechanism: token budget · chunked prefill · paged-KV admission · recompute
   │
   ▼
Pluggable step cost model (parametric v1 / calibrated v2)
   │
   ▼
Deterministic event loop ──► metrics ──► rank-stability · regret · SLO-goodput
```

- **Policy** (`src/policy.rs`) only *ranks* eligible requests.
- **Mechanism** (`src/mechanism.rs`) owns token budget, KV admission, chunking,
  and preemption.
- **Actual output length is a private field**; deployable policies receive only
  `PolicyView`, which structurally cannot carry it. Only the `oracle_srpt`
  baseline is fed true remaining length, through a dedicated engine hook.
  This anti-leakage guarantee is enforced by the type system **and** a property
  test. See [`docs/adr/0003`](docs/adr/0003-policy-mechanism-boundary-and-anti-leakage.md).

## Trace viewer

`schedlab trace --out results/events.csv` emits a per-step event stream. Render
it as a static timeline (`scripts/plot.py` → `results/trace_timeline.png`) or
open [`docs/trace_viewer.html`](docs/trace_viewer.html) in a browser and load the
CSV for an interactive view of KV occupancy, queue depth, batch composition, and
preemptions.

![trace timeline](results/trace_timeline.png)

*KV fills to the watermark and stays pinned; the grey band is recompute
preemptions firing every few steps; the queue (orange) builds under overload and
drains once arrivals taper. Prefill token bursts are co-batched with decodes —
this is chunked prefill in action.*

## Policies

| Policy | Sees true length? | Idea |
|---|---|---|
| `fcfs` | no | arrival order (baseline) |
| `noisy_srpt` | **no** | predicted-shortest-remaining-work (deployable) |
| `oracle_srpt` | yes (baseline only) | true-shortest-remaining-work (upper bound) |
| `vtc_fair` | no | VTC-style least-service-first — protects tenants from a noisy neighbor (see the fairness study) |

## Cost-model families (all swept)

| Family | Structure |
|---|---|
| `linear` | `base + a·prefill_tokens + b·decode_seqs` (context-free) |
| `context_aware` | adds a memory-bandwidth term ∝ resident context + prefill-attention |
| `piecewise` | fixed launch overhead + a utilization knee (superlinear past it) |

Every scheduler conclusion is reported per family, then labeled `stable` /
`conditional` / `inconclusive`. See
[`docs/adr/0002`](docs/adr/0002-parametric-cost-model-families.md).

## Correctness

- **Golden traces** (`tests/golden.rs`): hand-computed TTFT/TPOT/completion,
  chunked prefill, and recompute-preemption timings under a constant cost model.
- **Property tests** (`tests/properties.rs`): determinism (same seed ⇒ identical
  metrics), token/work conservation (all requests drain and emit exactly their
  output), cost-model monotonicity, and the no-future-info-leakage guarantee.
- **KV block conservation** (`free + allocated == total`) is asserted every step.
- **Measurement discipline**: warmup/measurement/drain windows, explicit
  censoring, common random numbers across policies, multiple seeds. See
  [`docs/adr/0004`](docs/adr/0004-overload-censoring-and-windows.md).

## Limitations (v1)

- **Parametric timing.** The cost families are plausible, not measured. v1
  predicts neither absolute latency nor which policy wins on a real GPU. That is
  the whole point of the rank-stability labeling and of v2.
- **Single GPU, dense decoder-only.** No TP/PP, disaggregation, or prefix reuse.
- **Cost model is parametric (v1).** Absolute latencies are illustrative until v2
  calibration; conclusions are labeled `stable` / `conditional` accordingly.

## Repo layout

```
src/          request state machine, paged KV, cost models, mechanism, policies, engine
tests/        golden traces + property tests (incl. fairness guarantee)
scripts/      plot.py, reproduce.sh, fetch_trace.py, calibrate.py + profile_vllm.py (v2)
traces/       normalized real traces (Azure LLM inference) + schema docs
docs/adr/     architecture decision records (0001–0005)
docs/blog/    "When does shortest-job-first stop winning?"
docs/         gpu-runbook.md (local + cloud-GPU steps), trace_viewer.html
results/      study CSV, summary, figures
.github/      CI (fmt, clippy -D warnings, tests, determinism smoke test)
```

License: MIT.
