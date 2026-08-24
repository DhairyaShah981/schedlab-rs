#!/usr/bin/env python3
"""Plot the schedlab-rs study results.

Reads a CSV produced by `schedlab sweep --out results/study.csv` and emits the
three "money shot" figures described in the scoping doc:

  1. goodput@SLO vs arrival rate, per policy (the load knee)
  2. mean goodput regret vs oracle as prediction error grows
  3. a rank-stability map: for each (workload, load) cell, does the winning
     policy stay the same across all cost-model families?

Pure stdlib CSV parsing; only matplotlib is required. Run:

    python3 scripts/plot.py results/study.csv results/
"""
import csv
import math
import sys
from collections import defaultdict

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
except ImportError:
    sys.stderr.write("matplotlib is required: pip install matplotlib\n")
    sys.exit(1)


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def fnum(x):
    try:
        return float(x)
    except ValueError:
        return 0.0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


# Two-sided 95% Student-t critical values by degrees of freedom (n-1). The sweep
# uses common random numbers across policies but few seeds, so a normal 1.96
# would understate the interval; fall back to 1.96 for large n.
TCRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
            7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def mean_ci(xs):
    """Return (mean, half-width of the 95% confidence interval)."""
    xs = list(xs)
    n = len(xs)
    m = mean(xs)
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    se = math.sqrt(var / n)
    t = TCRIT_95.get(n - 1, 1.96)
    return m, t * se


def band(ax, xs, means, halfs, color, alpha=0.15):
    lo = [m - h for m, h in zip(means, halfs)]
    hi = [m + h for m, h in zip(means, halfs)]
    ax.fill_between(xs, lo, hi, color=color, alpha=alpha, linewidth=0)


POLICY_ORDER = ["fcfs", "noisy_srpt", "vtc_fair", "oracle_srpt"]
POLICY_COLOR = {
    "fcfs": "#888888",
    "noisy_srpt": "#1f77b4",
    "vtc_fair": "#2ca02c",
    "oracle_srpt": "#d62728",
}


def plot_goodput_vs_load(rows, outdir, family="context_aware", sigma=None, prefix=""):
    workloads = sorted({r["workload"] for r in rows})
    # pick the middle sigma present if not specified
    sigmas = sorted({fnum(r["pred_sigma"]) for r in rows})
    if sigma is None:
        sigma = sigmas[len(sigmas) // 2] if sigmas else 0.0

    fig, axes = plt.subplots(1, len(workloads), figsize=(5 * len(workloads), 4), sharey=True)
    if len(workloads) == 1:
        axes = [axes]
    for ax, wl in zip(axes, workloads):
        for pol in POLICY_ORDER:
            series = defaultdict(list)
            for r in rows:
                if (
                    r["workload"] == wl
                    and r["cost_family"] == family
                    and r["policy"] == pol
                    and abs(fnum(r["pred_sigma"]) - sigma) < 1e-9
                ):
                    series[fnum(r["arrival_rps"])].append(fnum(r["goodput_at_slo"]))
            if not series:
                continue
            xs = sorted(series)
            stats = [mean_ci(series[x]) for x in xs]
            ys = [s[0] for s in stats]
            halfs = [s[1] for s in stats]
            c = POLICY_COLOR.get(pol)
            ax.plot(xs, ys, marker="o", label=pol, color=c)
            band(ax, xs, ys, halfs, c)
        ax.set_title(f"{wl}  (cost={family}, sigma={sigma})")
        ax.set_xlabel("arrival rate (req/s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("goodput @ SLO")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Goodput vs load — where does the scheduler stop keeping SLOs?  (bands = 95% CI)")
    fig.tight_layout()
    p = f"{outdir}/{prefix}goodput_vs_load.png"
    fig.savefig(p, dpi=130)
    print("wrote", p)


def plot_regret_vs_sigma(rows, outdir, family="context_aware", prefix=""):
    # oracle goodput per (workload, rps, sigma)
    oracle = defaultdict(list)
    for r in rows:
        if r["cost_family"] == family and r["policy"] == "oracle_srpt":
            key = (r["workload"], fnum(r["arrival_rps"]), fnum(r["pred_sigma"]))
            oracle[key].append(fnum(r["goodput_at_slo"]))
    oracle = {k: mean(v) for k, v in oracle.items()}

    regret = defaultdict(lambda: defaultdict(list))  # policy -> sigma -> [regret]
    for r in rows:
        if r["cost_family"] != family or r["policy"] == "oracle_srpt":
            continue
        key = (r["workload"], fnum(r["arrival_rps"]), fnum(r["pred_sigma"]))
        if key in oracle:
            regret[r["policy"]][fnum(r["pred_sigma"])].append(
                max(oracle[key] - fnum(r["goodput_at_slo"]), 0.0)
            )

    fig, ax = plt.subplots(figsize=(6, 4))
    for pol in POLICY_ORDER:
        if pol not in regret:
            continue
        xs = sorted(regret[pol])
        stats = [mean_ci(regret[pol][s]) for s in xs]
        ys = [s[0] for s in stats]
        halfs = [s[1] for s in stats]
        c = POLICY_COLOR.get(pol)
        ax.plot(xs, ys, marker="s", label=pol, color=c)
        band(ax, xs, ys, halfs, c)
    ax.set_xlabel("prediction error (lognormal sigma)")
    ax.set_ylabel("mean goodput regret vs oracle")
    ax.set_title("How fast does prediction error erode SRPT's edge?  (bands = 95% CI)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = f"{outdir}/{prefix}regret_vs_sigma.png"
    fig.savefig(p, dpi=130)
    print("wrote", p)


def plot_rank_stability(rows, outdir, sigma=None, prefix=""):
    families = sorted({r["cost_family"] for r in rows})
    workloads = sorted({r["workload"] for r in rows})
    rps_vals = sorted({fnum(r["arrival_rps"]) for r in rows})
    sigmas = sorted({fnum(r["pred_sigma"]) for r in rows})
    if sigma is None:
        sigma = sigmas[len(sigmas) // 2] if sigmas else 0.0

    # winner per (workload, rps, family): highest mean goodput (tie -> lower ttft_p99)
    agg = defaultdict(lambda: defaultdict(list))  # (wl,rps,fam,pol) -> metrics
    for r in rows:
        if abs(fnum(r["pred_sigma"]) - sigma) > 1e-9:
            continue
        k = (r["workload"], fnum(r["arrival_rps"]), r["cost_family"], r["policy"])
        agg[k]["g"].append(fnum(r["goodput_at_slo"]))
        agg[k]["t"].append(fnum(r["ttft_p99"]))

    def winner(wl, rps, fam):
        best, best_g, best_t = None, -1.0, float("inf")
        for pol in POLICY_ORDER:
            k = (wl, rps, fam, pol)
            if k not in agg:
                continue
            g, t = mean(agg[k]["g"]), mean(agg[k]["t"])
            if g > best_g + 1e-9 or (abs(g - best_g) <= 1e-9 and t < best_t):
                best, best_g, best_t = pol, g, t
        return best

    grid = []  # 0 stable, 1 conditional
    labels = []
    for wl in workloads:
        row_vals, row_lbls = [], []
        for rps in rps_vals:
            winners = {winner(wl, rps, fam) for fam in families}
            winners.discard(None)
            stable = len(winners) == 1
            row_vals.append(0 if stable else 1)
            row_lbls.append(
                next(iter(winners)) if stable else "/".join(sorted(w[:3] for w in winners))
            )
        grid.append(row_vals)
        labels.append(row_lbls)

    fig, ax = plt.subplots(figsize=(1.6 * len(rps_vals) + 2, 1.1 * len(workloads) + 2))
    cmap = ListedColormap(["#b7e4c7", "#f4a582"])  # green=stable, orange=conditional
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(rps_vals)))
    ax.set_xticklabels([f"{x:g}" for x in rps_vals])
    ax.set_yticks(range(len(workloads)))
    ax.set_yticklabels(workloads)
    ax.set_xlabel("arrival rate (req/s)")
    ax.set_title(f"Rank stability across cost families (sigma={sigma})\n"
                 f"green=stable winner, orange=cost-model-dependent")
    for i in range(len(workloads)):
        for j in range(len(rps_vals)):
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=8)
    fig.tight_layout()
    p = f"{outdir}/{prefix}rank_stability.png"
    fig.savefig(p, dpi=130)
    print("wrote", p)


def plot_trace(events_path, outdir):
    """Static trace timeline: KV occupancy, queue state, and preemptions."""
    rows = load(events_path)
    if not rows:
        return
    t = [fnum(r["t_ns"]) / 1e9 for r in rows]
    kv = [fnum(r["kv_used"]) / max(fnum(r["kv_total"]), 1) for r in rows]
    resident = [fnum(r["resident"]) for r in rows]
    waiting = [fnum(r["waiting"]) for r in rows]
    prefill = [fnum(r["prefill_tokens"]) for r in rows]
    decode = [fnum(r["decode_seqs"]) for r in rows]
    preempt_t = [t[i] for i, r in enumerate(rows) if fnum(r["preemptions"]) > 0]

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, kv, color="#d62728")
    ax[0].set_ylabel("KV utilization")
    ax[0].set_ylim(0, 1.02)
    for pt in preempt_t:
        ax[0].axvline(pt, color="#999", alpha=0.15, lw=0.5)
    ax[0].set_title("Trace timeline — KV occupancy (grey lines = preemption steps)")

    ax[1].plot(t, resident, label="resident", color="#1f77b4")
    ax[1].plot(t, waiting, label="waiting (queue)", color="#ff7f0e")
    ax[1].set_ylabel("sequences")
    ax[1].legend(fontsize=8)

    ax[2].plot(t, prefill, label="prefill tokens/step", color="#2ca02c")
    ax[2].plot(t, decode, label="decode seqs/step", color="#9467bd")
    ax[2].set_ylabel("tokens / seqs")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    p = f"{outdir}/trace_timeline.png"
    fig.savefig(p, dpi=130)
    print("wrote", p)


def plot_fairness(path, outdir):
    """Noisy-neighbor isolation: victim vs aggressor goodput as load rises."""
    rows = load(path)
    if not rows:
        return
    policies = ["fcfs", "noisy_srpt", "vtc_fair"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for col, title, a in [
        ("victim_goodput", "Well-behaved tenants (victims)", ax[0]),
        ("aggressor_goodput", "Aggressor (tenant 0, 55% of load)", ax[1]),
    ]:
        for pol in policies:
            series = defaultdict(list)
            for r in rows:
                if r["policy"] == pol:
                    series[fnum(r["rps"])].append(fnum(r[col]))
            if not series:
                continue
            xs = sorted(series)
            stats = [mean_ci(series[x]) for x in xs]
            ys = [s[0] for s in stats]
            halfs = [s[1] for s in stats]
            c = POLICY_COLOR.get(pol)
            a.plot(xs, ys, marker="o", label=pol, color=c)
            band(a, xs, ys, halfs, c)
        a.set_title(title)
        a.set_xlabel("arrival rate (req/s)")
        a.grid(alpha=0.3)
        a.set_ylim(-0.02, 1.05)
    ax[0].set_ylabel("goodput @ SLO")
    ax[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Noisy-neighbor isolation — FCFS sinks everyone; VTC protects the victims  (bands = 95% CI)")
    fig.tight_layout()
    p = f"{outdir}/fairness.png"
    fig.savefig(p, dpi=130)
    print("wrote", p)


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/study.csv"
    outdir = sys.argv[2] if len(sys.argv) > 2 else "results"
    rows = load(csv_path)
    if not rows:
        sys.stderr.write("no rows in %s\n" % csv_path)
        sys.exit(1)
    # a real-trace study (single workload "trace") gets a "trace_" filename prefix
    # so it doesn't clobber the synthetic figures.
    prefix = "trace_" if {r["workload"] for r in rows} == {"trace"} else ""
    plot_goodput_vs_load(rows, outdir, prefix=prefix)
    plot_regret_vs_sigma(rows, outdir, prefix=prefix)
    plot_rank_stability(rows, outdir, prefix=prefix)
    # optional: a trace timeline if an events file is present
    import os

    ev = os.path.join(outdir, "events.csv")
    if os.path.exists(ev):
        plot_trace(ev, outdir)
    fair = os.path.join(outdir, "fairness.csv")
    if os.path.exists(fair):
        plot_fairness(fair, outdir)


if __name__ == "__main__":
    main()
