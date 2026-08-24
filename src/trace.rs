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
