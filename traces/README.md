# Traces

Normalized real-world request traces for `schedlab run/sweep --workload trace`.

Schema (header included):

```
arrival_ns,prompt_tokens,output_tokens[,tenant]
```

`arrival_ns` is re-based so the first request arrives at 0. If you pass `--rps`,
the sim linearly rescales these timestamps to that mean arrival rate, so a single
trace can be swept across load.

## `azure_llm_conv.csv`

Derived from the **Azure LLM Inference Trace** (conversation split) — a real
production trace of GPT request arrivals with per-request context/generated
token counts.

- Source: [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)
  (`data/AzureLLMInferenceTrace_conv.csv`).
- License: **CC-BY-4.0** (attribution retained here).
- 19,366 requests, ~3,500 s span (native ~5.5 req/s), mean prompt ~1,155 tok,
  mean output ~211 tok. Prompt-heavy relative to the synthetic workloads, which
  is exactly why it stresses prefill capacity differently.

Regenerate (or fetch the `code` split) with:

```bash
python3 scripts/fetch_trace.py --split conv --out traces/azure_llm_conv.csv
```
