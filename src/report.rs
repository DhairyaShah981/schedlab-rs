//! CSV emission and in-Rust rank-stability / regret aggregation.
//!
//! Every scheduler conclusion is reported across cost-model families. A policy
//! that wins a scenario under *all* families is labeled `stable`; one that wins
//! under some but not all is `conditional`; ties/no-data are `inconclusive`.

use crate::config::RunConfig;
use crate::cost::CostFamily;
use crate::metrics::RunMetrics;
use crate::policy::PolicyKind;
use std::collections::BTreeMap;

pub const CSV_HEADER: &str = "policy,cost_family,workload,seed,arrival_rps,kv_blocks,max_batch_tokens,pred_sigma,num_tenants,\
completed,counted,ttft_p50,ttft_p90,ttft_p99,ttft_p999,tpot_p50,tpot_p99,e2e_p50,e2e_p99,\
throughput_tok_s,throughput_req_s,goodput_at_slo,kv_util_mean,preemptions,service_lag_max,jain,censored_frac,drained,steps";

pub fn csv_row(
    cfg: &RunConfig,
    policy: PolicyKind,
    family: CostFamily,
    m: &RunMetrics,
    steps: u64,
) -> String {
    format!(
        "{},{},{},{},{:.4},{},{},{:.4},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.4},{:.4},{:.4},{},{:.4},{:.4},{:.4},{},{}",
        policy.short(),
        family.short(),
        cfg.workload.short(),
        cfg.seed,
        cfg.arrival_rate_rps,
        cfg.kv_blocks,
        cfg.max_num_batched_tokens,
        cfg.prediction.rel_error_sigma,
        cfg.num_tenants,
        m.completed,
        m.counted,
        m.ttft_p50,
        m.ttft_p90,
        m.ttft_p99,
        m.ttft_p999,
        m.tpot_p50,
        m.tpot_p99,
        m.e2e_p50,
        m.e2e_p99,
        m.throughput_tok_s,
        m.throughput_req_s,
        m.goodput_at_slo,
        m.kv_util_mean,
        m.preemptions,
        m.service_lag_max,
        m.jain_index,
        m.censored_frac,
        m.drained as u8,
        steps,
    )
}

/// One collected data point for aggregation.
#[derive(Clone, Debug)]
pub struct Row {
    pub policy: PolicyKind,
    pub family: CostFamily,
    pub scenario: String,
    /// Higher is better after orientation (we orient goodput as-is).
    pub goodput: f64,
    pub ttft_p99: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stability {
    Stable,
    Conditional,
    Inconclusive,
}

impl Stability {
    pub fn label(&self) -> &'static str {
        match self {
            Stability::Stable => "STABLE",
            Stability::Conditional => "CONDITIONAL",
            Stability::Inconclusive => "INCONCLUSIVE",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScenarioVerdict {
    pub scenario: String,
    /// Winner per cost family (by goodput, tie-broken by lower ttft_p99).
    pub winners: BTreeMap<String, PolicyKind>,
    pub stability: Stability,
    /// The policy that wins under all families, if `Stable`.
    pub consensus_winner: Option<PolicyKind>,
}

/// For each scenario, find the winning policy under each cost family and label
/// how robust that verdict is across families.
pub fn rank_stability(rows: &[Row]) -> Vec<ScenarioVerdict> {
    // scenario -> family -> best (policy, goodput, ttft_p99)
    let mut by_scenario: BTreeMap<String, BTreeMap<String, (PolicyKind, f64, u64)>> =
        BTreeMap::new();

    for r in rows {
        let fam = r.family.short().to_string();
        let entry = by_scenario
            .entry(r.scenario.clone())
            .or_default()
            .entry(fam)
            .or_insert((r.policy, f64::MIN, u64::MAX));
        let better = r.goodput > entry.1 + 1e-9
            || ((r.goodput - entry.1).abs() <= 1e-9 && r.ttft_p99 < entry.2);
        if better {
            *entry = (r.policy, r.goodput, r.ttft_p99);
        }
    }

    let mut verdicts = Vec::new();
    for (scenario, fams) in by_scenario {
        let mut winners = BTreeMap::new();
        let mut distinct: Vec<PolicyKind> = Vec::new();
        for (fam, (pol, _, _)) in &fams {
            winners.insert(fam.clone(), *pol);
            if !distinct.contains(pol) {
                distinct.push(*pol);
            }
        }
        let stability = if fams.len() < CostFamily::ALL.len() {
            Stability::Inconclusive
        } else if distinct.len() == 1 {
            Stability::Stable
        } else {
            Stability::Conditional
        };
        let consensus_winner = if stability == Stability::Stable {
            distinct.first().copied()
        } else {
            None
        };
        verdicts.push(ScenarioVerdict {
            scenario,
            winners,
            stability,
            consensus_winner,
        });
    }
    verdicts
}

/// Regret of a deployable policy vs the oracle on the same scenario/family,
/// expressed as goodput lost (oracle_goodput - policy_goodput), clamped at 0.
pub fn regret_vs_oracle(rows: &[Row]) -> Vec<(String, String, PolicyKind, f64)> {
    let mut oracle: BTreeMap<(String, String), f64> = BTreeMap::new();
    for r in rows {
        if r.policy == PolicyKind::OracleSrpt {
            oracle.insert(
                (r.scenario.clone(), r.family.short().to_string()),
                r.goodput,
            );
        }
    }
    let mut out = Vec::new();
    for r in rows {
        if r.policy == PolicyKind::OracleSrpt {
            continue;
        }
        if let Some(og) = oracle.get(&(r.scenario.clone(), r.family.short().to_string())) {
            out.push((
                r.scenario.clone(),
                r.family.short().to_string(),
                r.policy,
                (og - r.goodput).max(0.0),
            ));
        }
    }
    out
}
