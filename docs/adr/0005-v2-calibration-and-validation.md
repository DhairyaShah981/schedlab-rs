# ADR 0005 — v2 calibration & real-vLLM rank validation (roadmap)

Status: proposed (v2) — **execution is hardware-gated; the harness ships in v1**

## Context
v1 is honest but limited: its cost models are plausible, not measured, so it
cannot claim which policy wins on a real GPU. The whole value of the
`stable` / `conditional` labeling is that it tells us *which* conclusions are
worth spending GPU hours to check. v2 spends them.

Fabricating calibration numbers would destroy the one thing this project is
about — matching claim strength to evidence — so v2's GPU run is deliberately
**not** faked. What ships in this repo is the full simulator-side harness so the
loop closes the moment real profiles exist.

## Decision
The v2 loop:
1. **Profile** one small open model on one NVIDIA GPU with vLLM: sweep
   pure-prefill, pure-decode, mixed batches, context-length scaling, and
   chunk-size regimes; log one row per step to a profile CSV
   (`prefill_tokens,decode_seqs,resident_tokens,max_context,step_ns`).
2. **Fit** the `context_aware` functional form with
   [`scripts/calibrate.py`](../../scripts/calibrate.py) → `model.json`, reporting
   train and **held-out** error. Coefficients are clamped non-negative so the
   fitted model keeps the monotonicity invariant v1 tests enforce.
3. **Drop in** the fitted model with no engine changes:
   `schedlab run --calibrated model.json ...` (functional form is identical, only
   the coefficients change).
4. **Validate** on held-out workloads: run matched arrival traces on both real
   vLLM and the calibrated sim, and compare TTFT/TPOT/goodput absolute error,
   **policy rank agreement**, and regret.

## Status of each piece (honest)
- Cost model plumbing (`ContextAware::from_json_file`, `--calibrated`): **done, in v1.**
- Fitting + held-out error harness (`scripts/calibrate.py`): **done, in v1**,
  with a `--synthetic` dry run that proves the pipeline mechanically (explicitly
  **not** a hardware result).
- GPU profiling + real-vLLM comparison: **pending hardware.** Not run, not faked.

## v2 claim gate
Only after the above: *on held-out workloads, the simulator preserves the real
system's policy ranking often enough to quantify where it is useful.* A negative
result is publishable and more credible than hiding mismatches. Every v1 caveat
stays intact anywhere the evidence doesn't yet support a stronger claim.
