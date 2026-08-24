# ADR 0004 — Measurement windows, censoring, and CRN

Status: accepted (v1)

## Context
Under overload an LLM serving queue grows without bound, and aggregate tail
statistics (p99 TTFT) become meaningless — they mostly measure how long the
experiment ran. Comparing policies also needs variance control, or differences
drown in seed noise.

## Decision
- **Windowing:** metrics are computed only over requests whose *arrival* falls
  in a measurement window `[warmup, end-drain)`. Startup and shutdown transients
  are excluded.
- **Censoring:** a counted request that never finishes within the run is
  reported as censored (`censored_frac`) rather than silently dropped or
  clamped. For finite offline traces the backlog always eventually drains, so
  `drained` is reported explicitly; a run that hits the step bound is flagged.
- **Little's law** is only trusted in stable, non-overloaded windows.
- **Common random numbers (CRN):** all policies are compared on the *same*
  seeded trace, so the arrival process and true lengths are identical across
  policies and only the scheduling decision differs. Multiple seeds give
  confidence bands.

## Consequences
- Overloaded cells are labeled, not misreported. A policy that "wins" only
  because everything collapsed to zero goodput is visible as such.
- Policy comparisons are paired (CRN), which sharply reduces the seeds needed to
  see a real difference.
