//! One end-to-end run: `(config, policy, cost family) -> RunMetrics`, with
//! warmup / measurement / drain windowing.

use crate::config::RunConfig;
use crate::cost::{CostFamily, CostModel};
use crate::engine::{Engine, EventRecord};
use crate::metrics::{self, RunMetrics, TenantMetrics};
use crate::policy::PolicyKind;
use crate::trace;

pub struct RunOutput {
    pub metrics: RunMetrics,
    pub steps: u64,
    pub events: Option<Vec<EventRecord>>,
    pub window_start_ns: u64,
    pub window_end_ns: u64,
    pub per_tenant: Vec<TenantMetrics>,
    /// Jain's index over per-tenant goodput (1.0 == perfectly fair).
    pub tenant_goodput_jain: f64,
    /// max/min ratio of per-tenant p99 TTFT (1.0 == equal, higher == starvation).
    pub tenant_ttft_disparity: f64,
}

/// Run a single simulation with one of the built-in parametric cost families.
pub fn run_once(
    cfg: &RunConfig,
    policy: PolicyKind,
    family: CostFamily,
    log_events: bool,
) -> RunOutput {
    let cost = family.build();
    run_with_cost(cfg, policy, cost.as_ref(), log_events)
}

/// Run a single simulation with an arbitrary cost model (used by the v2
/// calibrated model loaded from JSON). Same determinism guarantees.
pub fn run_with_cost(
    cfg: &RunConfig,
    policy: PolicyKind,
    cost: &dyn CostModel,
    log_events: bool,
) -> RunOutput {
    assert!(
        cfg.kv_fits_one_max_seq(),
        "infeasible config: KV pool ({} blocks x {} = {} tokens) cannot hold one max_seq_len={} sequence",
        cfg.kv_blocks,
        cfg.block_size,
        cfg.kv_blocks as u64 * cfg.block_size as u64,
        cfg.max_seq_len
    );

    let reqs = trace::generate(cfg);

    // Measurement window from arrival-order fractions.
    let n = reqs.len();
    let warm = (n as f64 * cfg.warmup_frac) as usize;
    let drain = (n as f64 * cfg.drain_frac) as usize;
    let window_start_ns = reqs.get(warm).map(|r| r.arrival_ns).unwrap_or(0);
    let window_end_ns = reqs
        .get(n.saturating_sub(drain).saturating_sub(1))
        .map(|r| r.arrival_ns + 1)
        .unwrap_or(u64::MAX);

    let pol = policy.build();
    let mut engine = Engine::new(cfg, reqs, pol, cost, log_events);

    // Generous step bound: worst case each request needs prompt+output steps.
    let max_steps = (cfg.num_requests as u64) * (cfg.max_seq_len as u64 + 2) + 1024;
    let tel = engine.run(max_steps);

    let metrics = metrics::compute(engine.requests(), &tel, window_start_ns, window_end_ns);
    let (per_tenant, tenant_goodput_jain, tenant_ttft_disparity) =
        metrics::compute_per_tenant(engine.requests(), window_start_ns, window_end_ns);
    let events = engine.event_log.clone();
    let steps = engine.step_count();

    RunOutput {
        metrics,
        steps,
        events,
        window_start_ns,
        window_end_ns,
        per_tenant,
        tenant_goodput_jain,
        tenant_ttft_disparity,
    }
}
