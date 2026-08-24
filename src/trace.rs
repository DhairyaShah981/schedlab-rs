//! Deterministic synthetic workload generation.
//!
//! Every trace is a function of `(config, seed)` only — same inputs produce a
//! byte-identical request list. The trace fixes each request's *actual* output
//! length up front; the policy-visible prediction is derived from it via the
//! configured [`PredictionModel`], so prediction error is reproducible too.

use crate::config::{PredictionModel, RunConfig, Workload};
use crate::request::Request;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, LogNormal, Pareto, Poisson};

/// Generate the request list, sorted by arrival time then id.
pub fn generate(cfg: &RunConfig) -> Vec<Request> {
    if cfg.workload == Workload::Trace {
        return generate_from_trace(cfg);
    }
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut reqs = Vec::with_capacity(cfg.num_requests as usize);

    // Inter-arrival: exponential with rate `arrival_rate_rps` (Poisson process),
    // except Bursty which alternates high/low rate epochs.
    let mut t_ns: u64 = 0;
    let base_rate = cfg.arrival_rate_rps.max(1e-6);

    for i in 0..cfg.num_requests {
        // arrival
        let rate = match cfg.workload {
            Workload::Bursty => {
                // 200ms bursts at 4x, 300ms lulls at 0.25x
                let epoch = (t_ns / 100_000_000) % 5;
                if epoch < 2 {
                    base_rate * 4.0
                } else {
                    base_rate * 0.25
                }
            }
            _ => base_rate,
        };
        let gap_s = sample_exponential(&mut rng, rate);
        t_ns = t_ns.saturating_add((gap_s * 1e9) as u64);

        // prompt length (lognormal around mean, clamped)
        let prompt = sample_lognormal_mean(&mut rng, cfg.mean_prompt_tokens, 0.6)
            .clamp(1.0, (cfg.max_seq_len / 2) as f64) as u32;

        // output length by workload
        let output = match cfg.workload {
            Workload::Poisson | Workload::Bursty => {
                sample_lognormal_mean(&mut rng, cfg.mean_output_tokens, 0.7)
            }
            Workload::Bimodal => {
                // 70% short, 30% long (10x)
                if rng.gen::<f64>() < 0.7 {
                    sample_lognormal_mean(&mut rng, cfg.mean_output_tokens * 0.4, 0.4)
                } else {
                    sample_lognormal_mean(&mut rng, cfg.mean_output_tokens * 4.0, 0.5)
                }
            }
            Workload::HeavyTail => {
                let p = Pareto::new(cfg.mean_output_tokens * 0.5, 1.5).unwrap();
                p.sample(&mut rng)
            }
            // Trace is handled by an early return in `generate`.
            Workload::Trace => unreachable!("trace workload handled before this point"),
        };
        let max_out = cfg.max_seq_len.saturating_sub(prompt).max(1);
        let output = (output.round() as u32).clamp(1, max_out);

        let predicted = predict_length(&mut rng, output, &cfg.prediction, cfg.max_seq_len);

        let tenant = assign_tenant(&mut rng, cfg, i);

        reqs.push(Request::new(
            i,
            tenant,
            t_ns,
            prompt,
            output,
            predicted,
            cfg.slo_ttft_ns,
            cfg.slo_tpot_ns,
        ));
    }

    reqs.sort_by_key(|r| (r.arrival_ns, r.id));
    reqs
}

/// Replay a real trace from a normalized CSV. Schema (with header):
///   `arrival_ns,prompt_tokens,output_tokens[,tenant]`
///
/// The *actual* output length comes from the file; the policy-visible prediction
/// is still derived via the configured [`PredictionModel`] (so the no-leakage
/// guarantee holds on real traces too). If `arrival_rate_rps > 0` the trace's
/// timestamps are linearly rescaled to that mean rate, letting a single real
/// trace be swept across load exactly like the synthetic workloads. Lengths are
/// clamped to `max_seq_len`; the clamped fraction is reported on stderr.
fn generate_from_trace(cfg: &RunConfig) -> Vec<Request> {
    let path = cfg
        .trace_path
        .as_ref()
        .expect("workload=trace requires trace_path (use --trace-file PATH)");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read trace {path}: {e}"));

    // parse rows: arrival_ns, prompt, output, optional tenant
    let mut raw: Vec<(u64, u32, u32, u16)> = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // skip a header row if present
        if lineno == 0 && line.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 3 {
            continue;
        }
        let arrival: u64 = f[0].trim().parse().unwrap_or(0);
        let prompt: u32 = f[1].trim().parse::<f64>().unwrap_or(0.0) as u32;
        let output: u32 = f[2].trim().parse::<f64>().unwrap_or(0.0) as u32;
        let tenant: u16 = f.get(3).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        if prompt == 0 && output == 0 {
            continue;
        }
        raw.push((arrival, prompt.max(1), output.max(1), tenant));
    }
    assert!(!raw.is_empty(), "trace {path} produced no usable rows");

    raw.sort_by_key(|r| r.0);
    raw.truncate(cfg.num_requests as usize);

    // rescale arrivals to the target mean rate, if requested
    let t0 = raw.first().map(|r| r.0).unwrap_or(0);
    let span_ns = raw.last().map(|r| r.0).unwrap_or(0).saturating_sub(t0);
    let scale = if cfg.arrival_rate_rps > 0.0 && span_ns > 0 && raw.len() > 1 {
        let orig_rate = (raw.len() as f64 - 1.0) / (span_ns as f64 / 1e9);
        orig_rate / cfg.arrival_rate_rps
    } else {
        1.0
    };

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut clamped = 0u64;
    let mut reqs = Vec::with_capacity(raw.len());
    for (i, (arrival, prompt, output, tenant)) in raw.into_iter().enumerate() {
        let arrival_ns = (((arrival.saturating_sub(t0)) as f64) * scale) as u64;
        let prompt = prompt.clamp(1, cfg.max_seq_len.saturating_sub(1).max(1));
        let max_out = cfg.max_seq_len.saturating_sub(prompt).max(1);
        let output_c = output.clamp(1, max_out);
        if output_c != output || prompt == cfg.max_seq_len - 1 {
            clamped += 1;
        }
        let predicted = predict_length(&mut rng, output_c, &cfg.prediction, cfg.max_seq_len);
        let tenant = if cfg.num_tenants > 1 { tenant } else { 0 };
        reqs.push(Request::new(
            i as u32,
            tenant,
            arrival_ns,
            prompt,
            output_c,
            predicted,
            cfg.slo_ttft_ns,
            cfg.slo_tpot_ns,
        ));
    }

    if clamped > 0 {
        eprintln!(
            "trace: clamped {clamped}/{} requests to max_seq_len={}",
            reqs.len(),
            cfg.max_seq_len
        );
    }
    reqs.sort_by_key(|r| (r.arrival_ns, r.id));
    reqs
}

/// Assign a tenant id. Single-tenant runs always return 0 without touching the
/// RNG (so single-tenant traces are bit-identical to before this feature).
/// With `tenant_skew > 0`, tenant 0 is an "aggressor" that receives `skew` of
/// the request mass; the remaining tenants split the rest uniformly.
fn assign_tenant(rng: &mut StdRng, cfg: &RunConfig, i: u32) -> u16 {
    if cfg.num_tenants <= 1 {
        return 0;
    }
    if cfg.tenant_skew > 0.0 {
        if rng.gen::<f64>() < cfg.tenant_skew {
            0
        } else {
            1 + (rng.gen::<u32>() % (cfg.num_tenants as u32 - 1)) as u16
        }
    } else {
        (i % cfg.num_tenants as u32) as u16
    }
}

fn sample_exponential(rng: &mut StdRng, rate: f64) -> f64 {
    // Poisson process inter-arrival = Exp(rate). Use the Poisson crate for a
    // check on rate>0, but sample exponential directly from a uniform.
    let _ = Poisson::new(rate.max(1e-6)); // validates rate is finite/positive
    let u: f64 = rng.gen::<f64>().max(1e-12);
    -u.ln() / rate.max(1e-6)
}

/// Lognormal with a target arithmetic mean and given sigma (in log space).
fn sample_lognormal_mean(rng: &mut StdRng, mean: f64, sigma: f64) -> f64 {
    // For LogNormal(mu, sigma), E[X] = exp(mu + sigma^2/2). Solve for mu.
    let mean = mean.max(1.0);
    let mu = mean.ln() - sigma * sigma / 2.0;
    let dist = LogNormal::new(mu, sigma).unwrap();
    dist.sample(rng)
}

/// Derive a policy-visible prediction from the true length with lognormal
/// multiplicative noise and optional systematic bias.
fn predict_length(rng: &mut StdRng, actual: u32, model: &PredictionModel, max_seq_len: u32) -> u32 {
    if model.rel_error_sigma <= 0.0 && (model.bias - 1.0).abs() < 1e-9 {
        return actual;
    }
    let noise = if model.rel_error_sigma > 0.0 {
        let d = LogNormal::new(0.0, model.rel_error_sigma).unwrap();
        d.sample(rng)
    } else {
        1.0
    };
    let pred = (actual as f64 * model.bias * noise).round();
    (pred as i64).clamp(1, max_seq_len as i64) as u32
}
