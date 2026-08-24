#!/usr/bin/env python3
"""v2 calibration harness — fit a `context_aware` cost model to real GPU profiles.

This is the simulator-side of v2. It does NOT itself run a GPU; it consumes a
profile CSV that you produce by timing real vLLM steps, and fits the coefficients
of the `context_aware` functional form:

    step_ns ≈ base
            + a * prefill_tokens
            + b * decode_seqs
            + c * resident_tokens
            + d * (prefill_tokens * max_context)

It writes `model.json` in exactly the shape `ContextAware` deserializes, so the
Rust sim can consume it directly:

    schedlab run --calibrated model.json --policy noisy_srpt --rps 20

Profile CSV columns (one row per timed step):
    prefill_tokens,decode_seqs,resident_tokens,max_context,step_ns

Usage:
    # fit from a real vLLM profile
    python3 scripts/calibrate.py --profile profiles/vllm_a100.csv --out results/model.json

    # DRY RUN (no GPU): synthesize a profile from a known model + noise to prove
    # the fit + validation pipeline works mechanically. This is NOT hardware
    # validation and is labeled as such in the output.
    python3 scripts/calibrate.py --synthetic --out results/model_dryrun.json
"""
import argparse
import csv
import json
import sys

try:
    import numpy as np
except ImportError:
    sys.stderr.write("numpy required: pip install numpy\n")
    sys.exit(1)

FEATURES = ["prefill_tokens", "decode_seqs", "resident_tokens", "max_context"]


def design_matrix(rows):
    X, y = [], []
    for r in rows:
        pf = float(r["prefill_tokens"])
        de = float(r["decode_seqs"])
        res = float(r["resident_tokens"])
        mc = float(r["max_context"])
        X.append([1.0, pf, de, res, pf * mc])
        y.append(float(r["step_ns"]))
    return np.array(X), np.array(y)


def fit(rows):
    X, y = design_matrix(rows)
    # ordinary least squares, then clamp negatives to keep the model monotonic
    # (adding work must never speed a step up — same invariant the Rust
    # `monotonic_self_check` enforces).
    with np.errstate(all="ignore"):
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        coef = np.clip(coef, 0.0, None)
        pred = X @ coef
    mae = float(np.mean(np.abs(pred - y)))
    denom = float(np.mean(y)) or 1.0
    return coef, mae, mae / denom


def to_model_json(coef):
    return {
        "base_ns": int(round(coef[0])),
        "ns_per_prefill_token": float(coef[1]),
        "ns_per_decode_seq": float(coef[2]),
        "ns_per_resident_token": float(coef[3]),
        "ns_prefill_attention": float(coef[4]),
    }


def load_profile(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def synthesize_profile(n=4000, seed=0):
    """Generate a stand-in profile from the built-in context_aware coefficients
    plus multiplicative noise. Proves the fit/validation loop end-to-end WITHOUT
    a GPU. Not a hardware result."""
    rng = np.random.default_rng(seed)
    true = dict(base=3_000_000.0, a=100_000.0, b=100_000.0, c=1_000.0, d=1.5)
    rows = []
    for _ in range(n):
        pf = int(rng.integers(0, 2048))
        de = int(rng.integers(0, 64))
        mc = int(rng.integers(0, 4096))
        res = int(de * rng.integers(0, mc + 1))
        base = (
            true["base"]
            + true["a"] * pf
            + true["b"] * de
            + true["c"] * res
            + true["d"] * pf * mc
        )
        step = max(1.0, base * float(rng.lognormal(0.0, 0.08)))
        rows.append(
            dict(
                prefill_tokens=pf,
                decode_seqs=de,
                resident_tokens=res,
                max_context=mc,
                step_ns=step,
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", help="vLLM profile CSV")
    ap.add_argument("--synthetic", action="store_true", help="dry run, no GPU")
    ap.add_argument("--out", default="results/model.json")
    ap.add_argument("--holdout", type=float, default=0.3)
    args = ap.parse_args()

    if args.synthetic:
        print("!! DRY RUN: synthesizing a profile — this is NOT hardware validation.")
        rows = synthesize_profile()
    elif args.profile:
        rows = load_profile(args.profile)
    else:
        ap.error("provide --profile PATH or --synthetic")

    # train / held-out split for honest error reporting
    k = int(len(rows) * (1 - args.holdout))
    train, test = rows[:k], rows[k:]

    coef, train_mae, train_rel = fit(train)
    model = to_model_json(coef)

    with open(args.out, "w") as f:
        json.dump(model, f, indent=2)

    print("fitted coefficients:")
    for key, val in model.items():
        print(f"  {key:<24} {val}")
    print(f"train MAE {train_mae/1e6:.4f} ms  (rel {train_rel:.4f})")

    if test:
        X, y = design_matrix(test)
        with np.errstate(all="ignore"):
            pred = X @ np.array([model[k] for k in [
                "base_ns", "ns_per_prefill_token", "ns_per_decode_seq",
                "ns_per_resident_token", "ns_prefill_attention"]])
        mae = float(np.mean(np.abs(pred - y)))
        print(f"HELD-OUT MAE {mae/1e6:.4f} ms  (rel {mae/(float(np.mean(y)) or 1):.4f})")

    print(f"wrote {args.out}")
    print("\nnext: schedlab run --calibrated %s --policy noisy_srpt --rps 20" % args.out)
    if args.synthetic:
        print("reminder: --synthetic proves the pipeline, it does NOT validate against real vLLM.")


if __name__ == "__main__":
    main()
