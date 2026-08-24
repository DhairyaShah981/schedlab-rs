#!/usr/bin/env bash
# One-command reproduction of the schedlab-rs v1 study.
#
#   ./scripts/reproduce.sh          # quick (<2 min, no GPU): sanity + quick sweep + plots
#   ./scripts/reproduce.sh full     # the full study grid (several minutes)
#
# Everything is deterministic: same command -> identical CSV.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-quick}"

echo "==> cargo test (golden traces + property tests)"
cargo test --release --quiet

echo "==> cost-model self-checks"
cargo run --release --quiet -- check

mkdir -p results
if [ "$MODE" = "full" ]; then
  echo "==> full study sweep -> results/study.csv"
  cargo run --release --quiet -- sweep --out results/study.csv | tee results/study_summary.txt
  CSV=results/study.csv
else
  echo "==> quick study sweep -> results/study_quick.csv"
  cargo run --release --quiet -- sweep --quick --out results/study_quick.csv | tee results/study_quick_summary.txt
  CSV=results/study_quick.csv
fi

echo "==> multi-tenant fairness study -> results/fairness.csv"
if [ "$MODE" = "full" ]; then
  cargo run --release --quiet -- fairness --out results/fairness.csv
else
  cargo run --release --quiet -- fairness --quick --out results/fairness.csv
fi

echo "==> real-trace study (Azure LLM inference) -> results/trace_study.csv"
if command -v python3 >/dev/null 2>&1; then
  [ -f traces/azure_llm_conv.csv ] || python3 scripts/fetch_trace.py --out traces/azure_llm_conv.csv || true
fi
if [ -f traces/azure_llm_conv.csv ]; then
  if [ "$MODE" = "full" ]; then
    cargo run --release --quiet -- sweep --trace-file traces/azure_llm_conv.csv --out results/trace_study.csv
  else
    cargo run --release --quiet -- sweep --quick --trace-file traces/azure_llm_conv.csv --out results/trace_study.csv
  fi
fi

echo "==> exporting a trace event stream for the viewer"
cargo run --release --quiet -- trace --policy noisy_srpt --family context_aware --rps 20 --out results/events.csv

if command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib" >/dev/null 2>&1; then
  echo "==> plotting figures -> results/*.png"
  python3 scripts/plot.py "$CSV" results/
  [ -f results/trace_study.csv ] && python3 scripts/plot.py results/trace_study.csv results/
else
  echo "!! matplotlib not available; skipping plots (pip install matplotlib to enable)"
fi

echo "==> done. See results/ for CSV, summary, and figures."
