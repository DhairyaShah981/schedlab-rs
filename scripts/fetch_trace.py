#!/usr/bin/env python3
"""Download a real public LLM-serving trace and normalize it to schedlab's schema.

Output schema (one request per row, header included):
    arrival_ns,prompt_tokens,output_tokens

Default source is the **Azure LLM Inference Trace** (conversation split), a real
production trace of arrival timestamps + context/generated token counts:
    https://github.com/Azure/AzurePublicDataset  (CC-BY-4.0)

The Rust sim consumes the output directly:
    cargo run --release -- run   --workload trace --trace-file traces/azure_llm_conv.csv --rps 20
    cargo run --release -- sweep --trace-file traces/azure_llm_conv.csv --out results/trace_study.csv

Usage:
    python3 scripts/fetch_trace.py --out traces/azure_llm_conv.csv          # full trace
    python3 scripts/fetch_trace.py --out traces/azure_llm_conv.csv --limit 4000
"""
import argparse
import csv
import sys
import urllib.request
from datetime import datetime

AZURE = {
    "conv": "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv",
    "code": "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv",
}


def parse_ts(s: str) -> float:
    """Azure timestamps look like '2023-11-16 18:15:46.6805900' (7-digit frac)."""
    s = s.strip()
    if "." in s:
        head, frac = s.split(".", 1)
        frac = (frac + "000000")[:6]  # microseconds
        s = f"{head}.{frac}"
        fmt = "%Y-%m-%d %H:%M:%S.%f"
    else:
        fmt = "%Y-%m-%d %H:%M:%S"
    return datetime.strptime(s, fmt).timestamp()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(AZURE), default="conv")
    ap.add_argument("--url", help="override source URL (must match Azure schema)")
    ap.add_argument("--out", default="traces/azure_llm_conv.csv")
    ap.add_argument("--limit", type=int, default=0, help="cap rows (0 = all)")
    args = ap.parse_args()

    url = args.url or AZURE[args.split]
    print(f"downloading {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            text = r.read().decode("utf-8")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"download failed: {e}")

    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        sys.exit("no rows parsed — did the source schema change?")

    # normalize: TIMESTAMP -> arrival_ns (relative to first), tokens straight through
    t0 = None
    out = []
    for r in rows:
        try:
            ts = parse_ts(r["TIMESTAMP"])
            pf = int(float(r["ContextTokens"]))
            og = int(float(r["GeneratedTokens"]))
        except (KeyError, ValueError):
            continue
        if pf <= 0 or og <= 0:
            continue
        if t0 is None:
            t0 = ts
        out.append((int(round((ts - t0) * 1e9)), pf, og))

    out.sort(key=lambda x: x[0])
    if args.limit > 0:
        out = out[: args.limit]

    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arrival_ns", "prompt_tokens", "output_tokens"])
        w.writerows(out)

    span_s = (out[-1][0] - out[0][0]) / 1e9 if len(out) > 1 else 0.0
    rate = (len(out) - 1) / span_s if span_s > 0 else 0.0
    mean_pf = sum(r[1] for r in out) / len(out)
    mean_og = sum(r[2] for r in out) / len(out)
    print(f"wrote {len(out)} requests to {args.out}")
    print(f"  span {span_s:.1f}s  native rate ~{rate:.1f} req/s")
    print(f"  mean prompt {mean_pf:.0f} tok, mean output {mean_og:.0f} tok")
    print("note: pass --rps to the sim to rescale this trace to a target load.")


if __name__ == "__main__":
    main()
