//! Metrics: latency percentiles, throughput, goodput@SLO, KV utilization, and
//! VTC-style fairness (normalized service lag over simultaneously-backlogged
//! tenants; Jain's index secondary).

use crate::request::Request;
use std::collections::HashMap;

/// Percentile from a sorted slice using nearest-rank. Empty -> 0.
pub fn percentile_sorted(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

#[derive(Clone, Debug, Default)]
pub struct RunMetrics {
    pub completed: u64,
    pub counted: u64,
    /// TTFT percentiles (ns).
    pub ttft_p50: u64,
    pub ttft_p90: u64,
    pub ttft_p99: u64,
    pub ttft_p999: u64,
    pub ttft_mean: u64,
    /// TPOT percentiles (ns).
    pub tpot_p50: u64,
    pub tpot_p99: u64,
    /// End-to-end percentiles (ns).
    pub e2e_p50: u64,
    pub e2e_p99: u64,
    pub throughput_tok_s: f64,
    pub throughput_req_s: f64,
    pub goodput_at_slo: f64,
    pub kv_util_mean: f64,
    pub preemptions: u64,
    /// Max normalized service lag between simultaneously-backlogged tenants.
    pub service_lag_max: f64,
    pub jain_index: f64,
    /// Fraction of counted requests censored (arrived but never finished).
    pub censored_frac: f64,
    pub drained: bool,
}

/// Inputs the engine accumulates during a run and hands to metric computation.
#[derive(Clone, Debug, Default)]
pub struct RunTelemetry {
    pub sim_end_ns: u64,
    pub kv_util_sum: f64,
    pub kv_util_samples: u64,
    pub total_tokens_generated: u64,
    pub drained: bool,
    /// Per-tenant total tokens of service received (for fairness).
    pub tenant_service: HashMap<u16, f64>,
    /// Per-tenant weight.
    pub tenant_weight: HashMap<u16, f64>,
    /// Tenants that were simultaneously backlogged at some point.
    pub backlogged_tenants: Vec<u16>,
}

/// Compute run metrics over the requests whose arrival fell in the measurement
/// window `[window_start_ns, window_end_ns)`. Requests outside the window are
/// ignored (warmup/drain). A counted request that never finished is censored.
pub fn compute(
    reqs: &HashMap<u32, Request>,
    tel: &RunTelemetry,
    window_start_ns: u64,
    window_end_ns: u64,
) -> RunMetrics {
    let mut ttft = Vec::new();
    let mut tpot = Vec::new();
    let mut e2e = Vec::new();
    let mut counted = 0u64;
    let mut completed = 0u64;
    let mut censored = 0u64;
    let mut good = 0u64;
    let mut preemptions = 0u64;

    for r in reqs.values() {
        if r.arrival_ns < window_start_ns || r.arrival_ns >= window_end_ns {
            continue;
        }
        counted += 1;
        preemptions += r.preemptions as u64;
        if let Some(f) = r.finish_ns {
            completed += 1;
            let t = r.ttft_ns().unwrap_or(0);
            ttft.push(t);
            if let Some(tp) = r.mean_tpot_ns() {
                tpot.push(tp);
            }
            e2e.push(f - r.arrival_ns);
            // goodput: met both TTFT and TPOT SLOs (0 == no SLO on that axis)
            let ttft_ok = r.slo_ttft_ns == 0 || t <= r.slo_ttft_ns;
            let tpot_ok = r.slo_tpot_ns == 0 || r.mean_tpot_ns().is_none_or(|x| x <= r.slo_tpot_ns);
            if ttft_ok && tpot_ok {
                good += 1;
            }
        } else {
            censored += 1;
        }
    }

    ttft.sort_unstable();
    tpot.sort_unstable();
    e2e.sort_unstable();

    let window_s = ((window_end_ns.saturating_sub(window_start_ns)).max(1)) as f64 / 1e9;
    let ttft_mean = if ttft.is_empty() {
        0
    } else {
        (ttft.iter().map(|&x| x as u128).sum::<u128>() / ttft.len() as u128) as u64
    };

    RunMetrics {
        completed,
        counted,
        ttft_p50: percentile_sorted(&ttft, 50.0),
        ttft_p90: percentile_sorted(&ttft, 90.0),
        ttft_p99: percentile_sorted(&ttft, 99.0),
        ttft_p999: percentile_sorted(&ttft, 99.9),
        ttft_mean,
        tpot_p50: percentile_sorted(&tpot, 50.0),
        tpot_p99: percentile_sorted(&tpot, 99.0),
        e2e_p50: percentile_sorted(&e2e, 50.0),
        e2e_p99: percentile_sorted(&e2e, 99.0),
        throughput_tok_s: tel.total_tokens_generated as f64 / (tel.sim_end_ns.max(1) as f64 / 1e9),
        throughput_req_s: completed as f64 / window_s,
        goodput_at_slo: if counted > 0 {
            good as f64 / counted as f64
        } else {
            0.0
        },
        kv_util_mean: if tel.kv_util_samples > 0 {
            tel.kv_util_sum / tel.kv_util_samples as f64
        } else {
            0.0
        },
        preemptions,
        service_lag_max: service_lag_max(tel),
        jain_index: jain_index(tel),
        censored_frac: if counted > 0 {
            censored as f64 / counted as f64
        } else {
            0.0
        },
        drained: tel.drained,
    }
}

/// Per-tenant latency/goodput breakdown over the measurement window. Used by
/// the fairness study: the interesting quantity is how *unequally* tenants are
/// treated under contention, which end-of-run cumulative service cannot show
/// (a finite trace always drains, so totals are policy-independent).
#[derive(Clone, Debug)]
pub struct TenantMetrics {
    pub tenant: u16,
    pub counted: u64,
    pub ttft_p50: u64,
    pub ttft_p99: u64,
    pub goodput_at_slo: f64,
}

/// Compute per-tenant metrics plus two disparity summaries:
/// - Jain's index over per-tenant goodput (1.0 == perfectly equal), and
/// - the max/min ratio of per-tenant p99 TTFT (1.0 == equal; higher == one
///   tenant is starved).
pub fn compute_per_tenant(
    reqs: &HashMap<u32, Request>,
    window_start_ns: u64,
    window_end_ns: u64,
) -> (Vec<TenantMetrics>, f64, f64) {
    let mut by_tenant: std::collections::BTreeMap<u16, (Vec<u64>, u64, u64)> =
        std::collections::BTreeMap::new();
    for r in reqs.values() {
        if r.arrival_ns < window_start_ns || r.arrival_ns >= window_end_ns {
            continue;
        }
        let e = by_tenant.entry(r.tenant).or_default();
        e.1 += 1; // counted
        if let Some(f) = r.finish_ns {
            let t = r.ttft_ns().unwrap_or(0);
            e.0.push(t);
            let ttft_ok = r.slo_ttft_ns == 0 || t <= r.slo_ttft_ns;
            let tpot_ok = r.slo_tpot_ns == 0 || r.mean_tpot_ns().is_none_or(|x| x <= r.slo_tpot_ns);
            let _ = f;
            if ttft_ok && tpot_ok {
                e.2 += 1; // good
            }
        }
    }

    let mut out = Vec::new();
    for (tenant, (mut ttfts, counted, good)) in by_tenant {
        ttfts.sort_unstable();
        out.push(TenantMetrics {
            tenant,
            counted,
            ttft_p50: percentile_sorted(&ttfts, 50.0),
            ttft_p99: percentile_sorted(&ttfts, 99.0),
            goodput_at_slo: if counted > 0 {
                good as f64 / counted as f64
            } else {
                0.0
            },
        });
    }

    // Jain over per-tenant goodput.
    let g: Vec<f64> = out.iter().map(|t| t.goodput_at_slo).collect();
    let jain = if g.is_empty() {
        1.0
    } else {
        let sum: f64 = g.iter().sum();
        let sum_sq: f64 = g.iter().map(|v| v * v).sum();
        if sum_sq <= 0.0 {
            1.0
        } else {
            (sum * sum) / (g.len() as f64 * sum_sq)
        }
    };

    // Max/min ratio of per-tenant p99 TTFT.
    let ttft99: Vec<f64> = out
        .iter()
        .filter(|t| t.ttft_p99 > 0)
        .map(|t| t.ttft_p99 as f64)
        .collect();
    let ttft_disparity = if ttft99.len() < 2 {
        1.0
    } else {
        let mx = ttft99.iter().cloned().fold(f64::MIN, f64::max);
        let mn = ttft99.iter().cloned().fold(f64::MAX, f64::min);
        if mn > 0.0 {
            mx / mn
        } else {
            1.0
        }
    };

    (out, jain, ttft_disparity)
}

/// Max pairwise gap in weighted service between backlogged tenants, normalized
/// by mean service. 0 == perfectly fair. This is the VTC-style primary fairness
/// metric.
fn service_lag_max(tel: &RunTelemetry) -> f64 {
    let tenants: Vec<u16> = if tel.backlogged_tenants.is_empty() {
        tel.tenant_service.keys().copied().collect()
    } else {
        tel.backlogged_tenants.clone()
    };
    if tenants.len() < 2 {
        return 0.0;
    }
    let weighted: Vec<f64> = tenants
        .iter()
        .map(|t| {
            let w = *tel.tenant_weight.get(t).unwrap_or(&1.0);
            tel.tenant_service.get(t).copied().unwrap_or(0.0) / w
        })
        .collect();
    let mean = weighted.iter().sum::<f64>() / weighted.len() as f64;
    if mean <= 0.0 {
        return 0.0;
    }
    let max = weighted.iter().cloned().fold(f64::MIN, f64::max);
    let min = weighted.iter().cloned().fold(f64::MAX, f64::min);
    (max - min) / mean
}

/// Jain's fairness index over weighted service (secondary metric). 1.0 == fair.
fn jain_index(tel: &RunTelemetry) -> f64 {
    let x: Vec<f64> = tel
        .tenant_service
        .iter()
        .map(|(t, s)| s / *tel.tenant_weight.get(t).unwrap_or(&1.0))
        .collect();
    if x.is_empty() {
        return 1.0;
    }
    let sum: f64 = x.iter().sum();
    let sum_sq: f64 = x.iter().map(|v| v * v).sum();
    if sum_sq <= 0.0 {
        return 1.0;
    }
    (sum * sum) / (x.len() as f64 * sum_sq)
}
