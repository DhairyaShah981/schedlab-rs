#!/usr/bin/env python3
"""v2 GPU profiler — produce the profile CSV that `calibrate.py` consumes.

This is the *producer* half of the v2 calibration loop. It runs real vLLM on a
real NVIDIA GPU and emits per-operating-point step timings in exactly the schema
`calibrate.py` expects:

    prefill_tokens,decode_seqs,resident_tokens,max_context,step_ns

REQUIRES A GPU + vLLM. It will refuse to fabricate numbers on CPU. If you only
want to prove the fit pipeline without hardware, use `calibrate.py --synthetic`.

Method (public `vllm.LLM` API only, so it survives vLLM version churn):

  We do NOT scrape scheduler internals. Instead we measure at *controlled
  operating points* where we know the batch composition by construction, and
  isolate the two cost regimes the `context_aware` model needs:

    - PURE PREFILL: send a batch of B prompts of length P with max_tokens=1.
      The measured time is one prefill of B*P tokens at context P.
        row: prefill_tokens=B*P, decode_seqs=0, resident_tokens=0,
             max_context=P, step_ns=t_prefill
    - PURE DECODE: send the same B prompts with max_tokens=T (T large,
      ignore_eos). Subtract the measured prefill time and divide by T to get the
      mean decode-step time at resident ~= B*(P + T/2), context ~= P+T.
        row: prefill_tokens=0, decode_seqs=B, resident_tokens=B*(P+T/2),
             max_context=P+T, step_ns=(t_total - t_prefill)/T

  Together the prefill points identify {base, ns_per_prefill_token,
  ns_prefill_attention} and the decode points identify {ns_per_decode_seq,
  ns_per_resident_token}. That's all five coefficients of `ContextAware`.

Honest caveats (put these in your writeup, do not hide them):
  - Keep P <= max_num_batched_tokens so a prefill is a single chunk; otherwise
    chunked prefill splits it across steps and t_prefill over-counts.
  - This is an operating-point calibration, not a per-scheduler-step trace. It is
    good enough to fit a linear cost model; it is not a claim about vLLM's exact
    internal step accounting.
  - Report held-out error from calibrate.py. A poor held-out fit means the
    functional form is wrong for this GPU/model — that is itself a finding.

Usage (on the GPU box):
    python3 scripts/profile_vllm.py \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --out profiles/profile.csv

Then fit + drop into the sim:
    python3 scripts/calibrate.py --profile profiles/profile.csv --out results/model.json
    cargo run --release -- run --calibrated results/model.json --policy noisy_srpt --rps 20
"""
import argparse
import csv
import os
import sys
import time


def die(msg: str, code: int = 1):
    sys.stderr.write(msg.rstrip() + "\n")
    sys.exit(code)


def require_gpu_and_vllm(allow_cpu: bool):
    try:
        import torch  # noqa: F401
    except ImportError:
        die("torch not found. Install vLLM on a CUDA box: pip install vllm")
    import torch

    if not torch.cuda.is_available() and not allow_cpu:
        die(
            "No CUDA GPU visible. This profiler measures real GPU step cost and "
            "refuses to produce meaningless CPU numbers.\n"
            "  - On a GPU box: check `nvidia-smi` and your CUDA/vLLM install.\n"
            "  - No GPU? Use the dry run instead: "
            "python3 scripts/calibrate.py --synthetic"
        )
    try:
        from vllm import LLM, SamplingParams  # noqa: F401
    except ImportError:
        die("vLLM not installed. On a CUDA box: pip install vllm")


def build_prompt(approx_tokens: int) -> str:
    # ~1 token per short word for most tokenizers; exact count is measured back
    # from the RequestOutput, so this only needs to be in the right ballpark.
    return ("token " * max(1, approx_tokens)).strip()


def time_generate(llm, prompts, max_tokens):
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    t0 = time.perf_counter_ns()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    t1 = time.perf_counter_ns()
    return outs, (t1 - t0)


def measured_prompt_tokens(outs) -> int:
    total = 0
    for o in outs:
        ids = getattr(o, "prompt_token_ids", None)
        total += len(ids) if ids is not None else 0
    return total


def main():
    ap = argparse.ArgumentParser(description="Profile real vLLM into a calibrate.py CSV")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="profiles/profile.csv")
    ap.add_argument("--batches", default="1,2,4,8", help="comma list of batch sizes B")
    ap.add_argument("--prompt-lens", default="128,256,512,1024", help="comma list of P")
    ap.add_argument("--decode-steps", type=int, default=128, help="T decode tokens")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--enforce-eager", action="store_true",
                    help="disable CUDA graphs for cleaner (but non-serving) timing")
    ap.add_argument("--allow-cpu", action="store_true",
                    help=argparse.SUPPRESS)  # for smoke-testing the script only
    args = ap.parse_args()

    require_gpu_and_vllm(args.allow_cpu)
    from vllm import LLM

    batches = [int(x) for x in args.batches.split(",") if x]
    prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x]
    T = args.decode_steps

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f"loading {args.model} (max_model_len={args.max_model_len}) ...")
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=args.enforce_eager,
    )

    # warmup: compile / capture graphs so the first timed point isn't an outlier
    print("warmup ...")
    time_generate(llm, [build_prompt(64)], max_tokens=8)

    rows = []
    for B in batches:
        for P in prompt_lens:
            prompts = [build_prompt(P) for _ in range(B)]

            # pure prefill: one step, max_tokens=1
            outs_pf, t_pf = time_generate(llm, prompts, max_tokens=1)
            pf_tokens = measured_prompt_tokens(outs_pf)
            ctx_pf = pf_tokens // max(1, B)
            rows.append(dict(
                prefill_tokens=pf_tokens, decode_seqs=0, resident_tokens=0,
                max_context=ctx_pf, step_ns=int(t_pf),
            ))

            # pure decode: T steps; subtract prefill, divide by T
            outs_dec, t_total = time_generate(llm, prompts, max_tokens=T)
            per_decode = max(1.0, (t_total - t_pf) / T)
            mean_resident = int(B * (ctx_pf + T / 2))
            rows.append(dict(
                prefill_tokens=0, decode_seqs=B, resident_tokens=mean_resident,
                max_context=ctx_pf + T, step_ns=int(per_decode),
            ))

            print(f"  B={B:>2} P~{ctx_pf:<5} prefill={t_pf/1e6:8.3f}ms "
                  f"decode/step={per_decode/1e6:8.4f}ms")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["prefill_tokens", "decode_seqs", "resident_tokens",
                        "max_context", "step_ns"],
        )
        w.writeheader()
        w.writerows(rows)

    print(f"\nwrote {len(rows)} operating points to {args.out}")
    print("next:")
    print(f"  python3 scripts/calibrate.py --profile {args.out} --out results/model.json")
    print("  cargo run --release -- run --calibrated results/model.json --policy noisy_srpt --rps 20")


if __name__ == "__main__":
    main()
