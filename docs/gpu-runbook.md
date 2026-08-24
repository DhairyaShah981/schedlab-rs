# Runbook: local testing + v2 GPU calibration

Two paths. **Local** needs no GPU and reproduces the entire v1 study. **Cloud
GPU** runs the v2 calibration loop: profile real vLLM → fit the cost model →
drop it into the sim → check whether the simulated policy rankings survive.

---

## A. Local (no GPU) — reproduce v1

Everything v1 claims is CPU-only and deterministic.

```bash
# Rust toolchain (once)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# correctness gates
cargo test --release            # 4 golden + 6 property tests
cargo run --release -- check    # cost-model monotonicity self-check

# the studies
cargo run --release -- sweep   --quick --out results/study_quick.csv   # <2 min
cargo run --release -- sweep           --out results/study.csv         # full grid
cargo run --release -- fairness        --out results/fairness.csv      # noisy-neighbor

# figures + the v2 fit pipeline dry run (still no GPU)
python3 -m pip install -r requirements.txt
python3 scripts/plot.py results/study.csv results/
python3 scripts/calibrate.py --synthetic --out results/model_dryrun.json
cargo run --release -- run --calibrated results/model_dryrun.json --policy noisy_srpt --rps 20
```

Or just run everything: `./scripts/reproduce.sh` (add `full` for the full grid).

The `--synthetic` calibrate proves the fit → `model.json` → sim loop works
end-to-end. It is **not** a hardware result and is labeled as such.

---

## B. Cloud GPU — the v2 calibration loop

Goal: replace the parametric cost model with one fitted to a real GPU, then test
whether the `conditional` scenarios (where the winning policy depends on the cost
model) resolve on measured coefficients.

### 1. Get a box

One modern NVIDIA GPU is enough (L4 / A10 / A100 / H100). A small model fits
comfortably. Providers that give a raw CUDA box by the hour:

| Provider | Notes |
|---|---|
| Runpod | "GPU Pod", PyTorch template, ~L4/A10 cheapest |
| Lambda Cloud | 1× A10 / A100 on-demand |
| Vast.ai | cheapest spot; pick a host with CUDA 12.x |

Pick a CUDA 12.x image with PyTorch preinstalled to avoid a driver fight.

### 2. Set up

```bash
# on the GPU box
nvidia-smi                       # confirm the GPU is visible
git clone https://github.com/DhairyaShah981/schedlab-rs && cd schedlab-rs

# rust (for the sim) + python deps
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source "$HOME/.cargo/env"
python3 -m pip install -r requirements.txt
python3 -m pip install vllm      # CUDA-specific, heavy (~minutes)
```

### 3. Profile → fit → drop in

```bash
# profile real vLLM into the calibrate.py schema
python3 scripts/profile_vllm.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --out profiles/profile.csv

# fit the context_aware coefficients, with held-out error
python3 scripts/calibrate.py --profile profiles/profile.csv --out results/model.json

# run the sim on measured coefficients (no engine changes — same functional form)
cargo run --release -- sweep --out results/study_calibrated.csv    # add --calibrated wiring per your model
cargo run --release -- run --calibrated results/model.json --policy noisy_srpt --rps 20
```

Read the **HELD-OUT MAE** from `calibrate.py`. A large held-out error means the
`context_aware` form is wrong for this GPU/model — a legitimate finding, not a
failure to hide.

### 4. Validate against real vLLM (the actual v2 claim)

Fitting coefficients only calibrates the cost *shape*. The claim that earns the
"9/10" is **rank agreement**: does the sim pick the same winning policy the real
system does, on held-out workloads?

```bash
# drive real vLLM with a matched Poisson arrival trace (vLLM ships this benchmark)
python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-0.5B-Instruct &
python3 benchmarks/benchmark_serving.py \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --request-rate 20 --num-prompts 2000 \
    --save-result --result-filename real_rps20.json
```

Then compare, per (workload, load):

- **absolute error** — sim vs real TTFT/TPOT/goodput,
- **rank agreement** — does the sim's best policy match real vLLM's?
- **regret** — goodput lost by trusting the sim's pick vs the real best.

Prioritize the **16 `conditional` scenarios** from the v1 sweep — those are
exactly where a wrong cost model flips the winner, so they are where measured
coefficients matter most. A negative result (sim disagrees) is publishable and
more credible than hiding the mismatch.

### Cost / time estimate (be honest with yourself)

- Profiling a 0.5B model: minutes of GPU time, a few dollars.
- Matched vLLM serving runs across policies/loads: a few GPU-hours.
- The bottleneck is not money, it's wiring the matched-trace comparison harness
  and interpreting rank agreement carefully. Budget a day, not an hour.
