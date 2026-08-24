//! schedlab — CLI for the scheduler policy lab.
//!
//! Subcommands:
//!   check                      run cost-model self-checks
//!   run                        one simulation, prints metrics JSON
//!   sweep   --out FILE         the full study sweep -> CSV + rank-stability
//!   trace   --out FILE         export a per-step event stream for the viewer

// The CLI intentionally starts from `RunConfig::default()` and overrides only
// the fields the user passed / the sweep varies; that reads far clearer than a
// giant struct-update literal per branch.
#![allow(clippy::field_reassign_with_default)]

use schedlab_rs::config::{RunConfig, Workload};
use schedlab_rs::cost::{self, CostFamily};
use schedlab_rs::policy::PolicyKind;
use schedlab_rs::report::{self, Row};
use schedlab_rs::sim;
use std::collections::HashMap;
use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    let flags = parse_flags(&args[2..]);

    match cmd {
        "check" => cmd_check(),
        "run" => cmd_run(&flags),
        "sweep" => cmd_sweep(&flags),
        "fairness" => cmd_fairness(&flags),
        "trace" => cmd_trace(&flags),
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    eprintln!(
        "schedlab — vLLM-V1 scheduler policy lab\n\
\n\
USAGE:\n\
  schedlab check\n\
  schedlab run   [--policy fcfs|noisy_srpt|oracle_srpt|vtc_fair] [--family linear|context_aware|piecewise]\n\
                 [--workload poisson|bimodal|bursty|heavy_tail] [--rps F] [--seed N] [--n N]\n\
                 [--kv-blocks N] [--max-batch-tokens N] [--pred-sigma F] [--tenants N]\n\
  schedlab sweep --out results.csv [--quick]\n\
  schedlab fairness --out fairness.csv [--quick]\n\
  schedlab trace --out events.csv [--policy ...] [--rps F] [--workload ...]\n"
    );
}

fn parse_flags(args: &[String]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(key) = a.strip_prefix("--") {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                m.insert(key.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                m.insert(key.to_string(), "true".to_string());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    m
}

fn cfg_from_flags(flags: &HashMap<String, String>) -> RunConfig {
    let mut cfg = RunConfig::default();
    if let Some(v) = flags.get("seed") {
        cfg.seed = v.parse().unwrap_or(cfg.seed);
    }
    if let Some(v) = flags.get("n") {
        cfg.num_requests = v.parse().unwrap_or(cfg.num_requests);
    }
    if let Some(v) = flags.get("rps") {
        cfg.arrival_rate_rps = v.parse().unwrap_or(cfg.arrival_rate_rps);
    }
    if let Some(v) = flags.get("workload") {
        if let Some(w) = Workload::parse(v) {
            cfg.workload = w;
        }
    }
    if let Some(v) = flags.get("kv-blocks") {
        cfg.kv_blocks = v.parse().unwrap_or(cfg.kv_blocks);
    }
    if let Some(v) = flags.get("max-batch-tokens") {
        cfg.max_num_batched_tokens = v.parse().unwrap_or(cfg.max_num_batched_tokens);
    }
    if let Some(v) = flags.get("pred-sigma") {
        cfg.prediction.rel_error_sigma = v.parse().unwrap_or(cfg.prediction.rel_error_sigma);
    }
    if let Some(v) = flags.get("tenants") {
        cfg.num_tenants = v.parse().unwrap_or(cfg.num_tenants);
    }
    if let Some(v) = flags.get("mean-prompt") {
        cfg.mean_prompt_tokens = v.parse().unwrap_or(cfg.mean_prompt_tokens);
    }
    if let Some(v) = flags.get("mean-output") {
        cfg.mean_output_tokens = v.parse().unwrap_or(cfg.mean_output_tokens);
    }
    if let Some(v) = flags.get("max-seq-len") {
        cfg.max_seq_len = v.parse().unwrap_or(cfg.max_seq_len);
    }
    // `--trace-file PATH` replays a real trace and forces workload=trace.
    if let Some(v) = flags.get("trace-file") {
        cfg.trace_path = Some(v.clone());
        cfg.workload = Workload::Trace;
        // real traces (e.g. Azure) carry prompts well past the synthetic default;
        // widen the sequence ceiling unless the caller set one explicitly.
        if !flags.contains_key("max-seq-len") {
            cfg.max_seq_len = 8192;
        }
    }
    cfg
}

fn cmd_check() {
    let mut ok = true;
    for fam in CostFamily::ALL {
        let model = fam.build();
        let mono = cost::monotonic_self_check(model.as_ref());
        println!("cost family {:<14} monotonic={}", fam.short(), mono);
        ok &= mono;
    }
    if ok {
        println!("ALL COST-MODEL SELF-CHECKS PASSED");
    } else {
        eprintln!("SELF-CHECKS FAILED");
        std::process::exit(1);
    }
}

fn cmd_run(flags: &HashMap<String, String>) {
    let cfg = cfg_from_flags(flags);
    let policy = flags
        .get("policy")
        .and_then(|s| PolicyKind::parse(s))
        .unwrap_or(PolicyKind::Fcfs);
    let family = flags
        .get("family")
        .and_then(|s| CostFamily::parse(s))
        .unwrap_or(CostFamily::Linear);

    // v2: `--calibrated model.json` loads a GPU-fitted cost model in place of a
    // parametric family. The functional form is the context-aware one.
    let (out, family_label) = if let Some(path) = flags.get("calibrated") {
        let model = schedlab_rs::cost::ContextAware::from_json_file(path)
            .unwrap_or_else(|e| panic!("failed to load calibrated model {path}: {e}"));
        (
            sim::run_with_cost(&cfg, policy, &model, false),
            "calibrated".to_string(),
        )
    } else {
        (
            sim::run_once(&cfg, policy, family, false),
            family.short().to_string(),
        )
    };
    let m = &out.metrics;
    // compact JSON, no serde needed
    let json = format!(
        concat!(
            "{{\n",
            "  \"policy\": \"{}\", \"cost_family\": \"{}\", \"workload\": \"{}\", \"rps\": {}, \"steps\": {},\n",
            "  \"completed\": {}, \"counted\": {}, \"drained\": {},\n",
            "  \"ttft_p50_ms\": {:.3}, \"ttft_p99_ms\": {:.3}, \"tpot_p50_ms\": {:.3},\n",
            "  \"throughput_tok_s\": {:.1}, \"goodput_at_slo\": {:.4}, \"kv_util_mean\": {:.4},\n",
            "  \"preemptions\": {}, \"service_lag_max\": {:.4}, \"jain\": {:.4}, \"censored_frac\": {:.4}\n",
            "}}"
        ),
        policy.short(),
        family_label,
        cfg.workload.short(),
        cfg.arrival_rate_rps,
        out.steps,
        m.completed,
        m.counted,
        m.drained,
        m.ttft_p50 as f64 / 1e6,
        m.ttft_p99 as f64 / 1e6,
        m.tpot_p50 as f64 / 1e6,
        m.throughput_tok_s,
        m.goodput_at_slo,
        m.kv_util_mean,
        m.preemptions,
        m.service_lag_max,
        m.jain_index,
        m.censored_frac,
    );
    println!("{json}");
}

fn cmd_sweep(flags: &HashMap<String, String>) {
    let out_path = flags
        .get("out")
        .cloned()
        .unwrap_or_else(|| "results.csv".to_string());
    let quick = flags.contains_key("quick");
    let trace_file = flags.get("trace-file").cloned();

    let seeds: Vec<u64> = if quick { vec![1, 2] } else { vec![1, 2, 3] };
    // Arrival grid is built around a single GPU's ~10 req/s sustainable capacity
    // in the millisecond cost regime, so it crosses underload -> knee -> overload.
    // The Azure trace has ~1150-token prompts (4.5x the synthetic default), which
    // slashes prefill capacity, so it gets its own low-rps grid around its knee.
    let rps_grid: Vec<f64> = if trace_file.is_some() {
        if quick {
            vec![1.0, 2.0]
        } else {
            vec![0.5, 1.0, 1.5, 2.0, 3.0]
        }
    } else if quick {
        vec![8.0, 20.0]
    } else {
        vec![6.0, 10.0, 14.0, 20.0, 28.0]
    };
    // Real-trace runs are ~3x costlier per run (prompt-heavy), so (like --quick)
    // trim the prediction-error grid to its endpoints (perfect vs noisy) to keep
    // the study tractable while still answering the rank-stability question.
    let sigma_grid: Vec<f64> = if trace_file.is_some() || quick {
        vec![0.0, 0.8]
    } else {
        vec![0.0, 0.5, 1.0]
    };
    // `--trace-file PATH` swaps the synthetic workloads for a single real trace,
    // swept across load by rescaling its timestamps to each rps.
    let workloads: Vec<Workload> = if trace_file.is_some() {
        vec![Workload::Trace]
    } else {
        vec![Workload::Poisson, Workload::Bimodal, Workload::HeavyTail]
    };
    let deployable = PolicyKind::DEPLOYABLE;

    let mut csv = String::new();
    csv.push_str(report::CSV_HEADER);
    csv.push('\n');

    let mut rows: Vec<Row> = Vec::new();
    let n_req = if trace_file.is_some() {
        if quick {
            1000
        } else {
            1600
        }
    } else if quick {
        800
    } else {
        1500
    };

    let mut total = 0u64;
    for &wl in &workloads {
        for &rps in &rps_grid {
            for &sigma in &sigma_grid {
                for &seed in &seeds {
                    let mut cfg = RunConfig::default();
                    cfg.workload = wl;
                    cfg.arrival_rate_rps = rps;
                    cfg.prediction.rel_error_sigma = sigma;
                    cfg.seed = seed;
                    cfg.num_requests = n_req;
                    if let Some(tf) = &trace_file {
                        cfg.trace_path = Some(tf.clone());
                        cfg.max_seq_len = 8192;
                    }

                    // scenario identifies everything except policy/family/seed
                    let scenario = format!("{}|rps{}|sig{}", wl.short(), rps, sigma);

                    // deployable policies + oracle, across all families
                    let mut policies = deployable.to_vec();
                    policies.push(PolicyKind::OracleSrpt);

                    for family in CostFamily::ALL {
                        for &policy in &policies {
                            // sigma only affects prediction-based policies; still
                            // run all for a clean matrix.
                            let out = sim::run_once(&cfg, policy, family, false);
                            csv.push_str(&report::csv_row(
                                &cfg,
                                policy,
                                family,
                                &out.metrics,
                                out.steps,
                            ));
                            csv.push('\n');
                            rows.push(Row {
                                policy,
                                family,
                                scenario: format!("{scenario}|seed{seed}"),
                                goodput: out.metrics.goodput_at_slo,
                                ttft_p99: out.metrics.ttft_p99,
                            });
                            total += 1;
                        }
                    }
                }
            }
        }
    }

    fs::write(&out_path, &csv).expect("write CSV");
    println!("wrote {} rows to {}", total, out_path);

    // In-Rust rank-stability summary (aggregated over seeds by majority).
    summarize_stability(&rows);
}

fn summarize_stability(rows: &[Row]) {
    // Collapse seeds: average goodput per (scenario-without-seed, family, policy).
    use std::collections::BTreeMap;
    let mut agg: BTreeMap<(String, String, String), (f64, u64, u64)> = BTreeMap::new();
    for r in rows {
        // strip |seedN
        let base = r
            .scenario
            .rsplit_once("|seed")
            .map(|(a, _)| a.to_string())
            .unwrap_or_else(|| r.scenario.clone());
        let key = (
            base,
            r.family.short().to_string(),
            r.policy.short().to_string(),
        );
        let e = agg.entry(key).or_insert((0.0, 0, 0));
        e.0 += r.goodput;
        e.1 += r.ttft_p99;
        e.2 += 1;
    }
    let mut collapsed: Vec<Row> = Vec::new();
    for ((scenario, fam, pol), (g, t, c)) in agg {
        collapsed.push(Row {
            policy: PolicyKind::parse(&pol).unwrap(),
            family: CostFamily::parse(&fam).unwrap(),
            scenario,
            goodput: g / c as f64,
            ttft_p99: t / c,
        });
    }

    let verdicts = report::rank_stability(&collapsed);
    let mut stable = 0;
    let mut conditional = 0;
    let mut inconclusive = 0;
    println!("\n=== RANK-STABILITY ACROSS COST-MODEL FAMILIES ===");
    for v in &verdicts {
        match v.stability {
            report::Stability::Stable => stable += 1,
            report::Stability::Conditional => conditional += 1,
            report::Stability::Inconclusive => inconclusive += 1,
        }
        let winner = v
            .consensus_winner
            .map(|p| p.short().to_string())
            .unwrap_or_else(|| {
                v.winners
                    .iter()
                    .map(|(f, p)| format!("{}:{}", f, p.short()))
                    .collect::<Vec<_>>()
                    .join(" ")
            });
        println!(
            "  [{:<11}] {:<28} -> {}",
            v.stability.label(),
            v.scenario,
            winner
        );
    }
    println!(
        "\nsummary: {} stable, {} conditional, {} inconclusive (of {} scenarios)",
        stable,
        conditional,
        inconclusive,
        verdicts.len()
    );

    // Regret headline.
    let regret = report::regret_vs_oracle(&collapsed);
    if !regret.is_empty() {
        let mut by_policy: BTreeMap<String, (f64, u64)> = BTreeMap::new();
        for (_s, _f, pol, r) in &regret {
            let e = by_policy.entry(pol.short().to_string()).or_insert((0.0, 0));
            e.0 += r;
            e.1 += 1;
        }
        println!("\n=== MEAN GOODPUT REGRET VS ORACLE ===");
        for (pol, (sum, c)) in by_policy {
            println!("  {:<12} {:.4}", pol, sum / c as f64);
        }
    }
}

fn cmd_fairness(flags: &HashMap<String, String>) {
    let out_path = flags
        .get("out")
        .cloned()
        .unwrap_or_else(|| "results/fairness.csv".to_string());
    let quick = flags.contains_key("quick");

    // A classic VTC scenario: 4 tenants, tenant 0 an aggressor sending ~55% of
    // the load; the other three share the rest. Under contention FCFS serves the
    // aggressor's flood by arrival order and starves the light tenants; VTC
    // prioritizes the least-served tenant and should equalize per-tenant goodput.
    let seeds: Vec<u64> = if quick { vec![1, 2] } else { vec![1, 2, 3] };
    let rps_grid: Vec<f64> = if quick {
        vec![10.0, 20.0]
    } else {
        vec![6.0, 10.0, 14.0, 20.0, 28.0]
    };
    let policies = [PolicyKind::Fcfs, PolicyKind::NoisySrpt, PolicyKind::VtcFair];
    let family = CostFamily::ContextAware;
    let n_req = if quick { 800 } else { 2000 };

    let mut csv = String::from(
        "policy,rps,seed,agg_goodput,aggressor_goodput,victim_goodput,goodput_jain,per_tenant_goodput\n",
    );
    // summary: policy -> rps -> (agg, aggressor, victim, n)
    use std::collections::BTreeMap;
    let mut agg: BTreeMap<(String, u64), (f64, f64, f64, u64)> = BTreeMap::new();

    for &rps in &rps_grid {
        for &seed in &seeds {
            for &policy in &policies {
                let mut cfg = RunConfig::default();
                cfg.workload = Workload::Poisson;
                cfg.arrival_rate_rps = rps;
                cfg.num_tenants = 4;
                cfg.tenant_skew = 0.55;
                cfg.seed = seed;
                cfg.num_requests = n_req;

                let out = sim::run_once(&cfg, policy, family, false);
                let (aggressor, victim) = aggressor_victim_goodput(&out.per_tenant);
                let per_tenant: Vec<String> = out
                    .per_tenant
                    .iter()
                    .map(|t| format!("t{}:{:.3}", t.tenant, t.goodput_at_slo))
                    .collect();
                csv.push_str(&format!(
                    "{},{},{},{:.4},{:.4},{:.4},{:.4},{}\n",
                    policy.short(),
                    rps,
                    seed,
                    out.metrics.goodput_at_slo,
                    aggressor,
                    victim,
                    out.tenant_goodput_jain,
                    per_tenant.join(";"),
                ));
                let e = agg
                    .entry((policy.short().to_string(), rps as u64))
                    .or_insert((0.0, 0.0, 0.0, 0));
                e.0 += out.metrics.goodput_at_slo;
                e.1 += aggressor;
                e.2 += victim;
                e.3 += 1;
            }
        }
    }

    fs::write(&out_path, &csv).expect("write fairness CSV");
    println!("wrote fairness study to {out_path}");

    println!("\n=== NOISY-NEIGHBOR ISOLATION (4 tenants; tenant0 sends 55% of load) ===");
    println!(
        "{:<12} {:>5} {:>10} {:>12} {:>12}",
        "policy", "rps", "agg_good", "aggressor", "victims"
    );
    for ((pol, rps), (a, ag, vi, n)) in &agg {
        println!(
            "{:<12} {:>5} {:>10.3} {:>12.3} {:>12.3}",
            pol,
            rps,
            a / *n as f64,
            ag / *n as f64,
            vi / *n as f64
        );
    }
    println!(
        "\ninterpretation: 'victims' = mean goodput of the 3 well-behaved tenants.\n\
         Under overload FCFS lets the aggressor's flood sink everyone; vtc_fair\n\
         throttles the aggressor to protect the victims. Higher victim goodput = better isolation."
    );
}

/// Split per-tenant goodput into (aggressor = tenant 0, victims = mean of the rest).
fn aggressor_victim_goodput(per_tenant: &[schedlab_rs::metrics::TenantMetrics]) -> (f64, f64) {
    let mut aggressor = 0.0;
    let mut victim_sum = 0.0;
    let mut victim_n = 0u32;
    for t in per_tenant {
        if t.tenant == 0 {
            aggressor = t.goodput_at_slo;
        } else {
            victim_sum += t.goodput_at_slo;
            victim_n += 1;
        }
    }
    let victim = if victim_n > 0 {
        victim_sum / victim_n as f64
    } else {
        0.0
    };
    (aggressor, victim)
}

fn cmd_trace(flags: &HashMap<String, String>) {
    let out_path = flags
        .get("out")
        .cloned()
        .unwrap_or_else(|| "events.csv".to_string());
    let mut cfg = cfg_from_flags(flags);
    if !flags.contains_key("n") {
        cfg.num_requests = 400;
    }
    let policy = flags
        .get("policy")
        .and_then(|s| PolicyKind::parse(s))
        .unwrap_or(PolicyKind::NoisySrpt);
    let family = flags
        .get("family")
        .and_then(|s| CostFamily::parse(s))
        .unwrap_or(CostFamily::ContextAware);

    let out = sim::run_once(&cfg, policy, family, true);
    let events = out.events.unwrap_or_default();
    let mut csv = String::from(
        "t_ns,step,kv_used,kv_total,resident,waiting,prefill_tokens,decode_seqs,preemptions\n",
    );
    for e in &events {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            e.t_ns,
            e.step,
            e.kv_used,
            e.kv_total,
            e.resident,
            e.waiting,
            e.prefill_tokens,
            e.decode_seqs,
            e.preemptions,
        ));
    }
    fs::write(&out_path, &csv).expect("write events CSV");
    println!("wrote {} events to {}", events.len(), out_path);
}
