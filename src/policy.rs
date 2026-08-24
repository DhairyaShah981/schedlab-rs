//! Scheduling policies.
//!
//! A policy's *only* job is to produce a priority ordering over eligible
//! requests. It does not allocate KV, set token budgets, or trigger preemption
//! — that is the mechanism's job (see `mechanism.rs`). The mechanism uses the
//! ordering for admission priority, prefill priority, and (in reverse) victim
//! selection.
//!
//! Deployable policies (`Fcfs`, `NoisyPredictedSrpt`, `VtcFair`) receive only
//! `PolicyView`s. The `OracleSrpt` baseline is special-cased by the engine and
//! is the only policy allowed to see true remaining length.

use crate::request::{PolicyView, RequestId, TenantId};
use std::collections::HashMap;

/// Context the mechanism hands to a policy each step (currently just the clock;
/// kept as a struct so fairness/aging policies can grow without signature
/// churn).
#[derive(Clone, Copy, Debug)]
pub struct SchedCtx {
    pub now_ns: u64,
}

/// A ranking is a list of request ids, highest priority first.
pub type Ranking = Vec<RequestId>;

pub trait Policy {
    /// Rank the eligible requests, best (should-run-first) to worst.
    fn rank(&mut self, views: &[PolicyView], ctx: &SchedCtx) -> Ranking;
    fn name(&self) -> &str;
    /// True only for the oracle baseline; the engine checks this before feeding
    /// it true-length information.
    fn is_oracle(&self) -> bool {
        false
    }
    /// Engine hook: only ever called when `is_oracle()` is true. Deployable
    /// policies keep the default no-op, which is why they *cannot* consume true
    /// length even if the engine had it.
    fn set_oracle_remaining(&mut self, _remaining: &HashMap<RequestId, u32>) {}
    /// Engine hook for fairness policies: record `tokens` of service delivered
    /// to `tenant` this step. No-op for non-fairness policies.
    fn record_service(&mut self, _tenant: TenantId, _tokens: f64) {}
}

/// First-come-first-served: order by arrival time, ties by id. Deterministic.
#[derive(Default)]
pub struct Fcfs;

impl Policy for Fcfs {
    fn rank(&mut self, views: &[PolicyView], _ctx: &SchedCtx) -> Ranking {
        let mut idx: Vec<&PolicyView> = views.iter().collect();
        idx.sort_by_key(|v| (v.arrival_ns, v.id));
        idx.into_iter().map(|v| v.id).collect()
    }
    fn name(&self) -> &str {
        "fcfs"
    }
}

/// Predicted-shortest-remaining-work first, using the (possibly wrong)
/// `predicted_output_len`. This is the *deployable* SRPT: it never sees the
/// truth. Ties broken by arrival then id for determinism.
#[derive(Default)]
pub struct NoisyPredictedSrpt;

impl Policy for NoisyPredictedSrpt {
    fn rank(&mut self, views: &[PolicyView], _ctx: &SchedCtx) -> Ranking {
        let mut idx: Vec<&PolicyView> = views.iter().collect();
        idx.sort_by_key(|v| (v.predicted_remaining(), v.arrival_ns, v.id));
        idx.into_iter().map(|v| v.id).collect()
    }
    fn name(&self) -> &str {
        "noisy_srpt"
    }
}

/// Oracle shortest-remaining-work. The engine populates a per-request true
/// remaining map into `oracle_remaining` before calling `rank`; this is the
/// *only* policy permitted to use it. It is an upper bound on what any
/// prediction-based policy could achieve, not a deployable policy.
#[derive(Default)]
pub struct OracleSrpt {
    /// request id -> true remaining output tokens, refreshed each step by the
    /// engine.
    pub oracle_remaining: HashMap<RequestId, u32>,
}

impl Policy for OracleSrpt {
    fn rank(&mut self, views: &[PolicyView], _ctx: &SchedCtx) -> Ranking {
        let mut idx: Vec<&PolicyView> = views.iter().collect();
        idx.sort_by_key(|v| {
            let rem = *self.oracle_remaining.get(&v.id).unwrap_or(&u32::MAX);
            (rem, v.arrival_ns, v.id)
        });
        idx.into_iter().map(|v| v.id).collect()
    }
    fn name(&self) -> &str {
        "oracle_srpt"
    }
    fn is_oracle(&self) -> bool {
        true
    }
    fn set_oracle_remaining(&mut self, remaining: &HashMap<RequestId, u32>) {
        self.oracle_remaining = remaining.clone();
    }
}

/// VTC-style fairness (stretch): prioritize the tenant with the least
/// accumulated service. Service is counted in tokens processed and fed back by
/// the engine each step. Within a tenant, FCFS.
#[derive(Default)]
pub struct VtcFair {
    /// tenant -> accumulated weighted service (tokens). Updated by the engine.
    pub service: HashMap<u16, f64>,
    /// tenant -> weight (default 1.0).
    pub weights: HashMap<u16, f64>,
}

impl VtcFair {
    fn tenant_lag(&self, tenant: u16) -> f64 {
        let w = *self.weights.get(&tenant).unwrap_or(&1.0);
        self.service.get(&tenant).copied().unwrap_or(0.0) / w
    }
}

impl Policy for VtcFair {
    fn rank(&mut self, views: &[PolicyView], _ctx: &SchedCtx) -> Ranking {
        let mut idx: Vec<&PolicyView> = views.iter().collect();
        idx.sort_by(|a, b| {
            let la = self.tenant_lag(a.tenant);
            let lb = self.tenant_lag(b.tenant);
            la.partial_cmp(&lb)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.arrival_ns.cmp(&b.arrival_ns))
                .then(a.id.cmp(&b.id))
        });
        idx.into_iter().map(|v| v.id).collect()
    }
    fn name(&self) -> &str {
        "vtc_fair"
    }
    fn record_service(&mut self, tenant: TenantId, tokens: f64) {
        *self.service.entry(tenant).or_insert(0.0) += tokens;
    }
}

/// Which policy to instantiate. Kept separate from the structs so config files
/// and the sweep runner can name policies by string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyKind {
    Fcfs,
    NoisySrpt,
    OracleSrpt,
    VtcFair,
}

impl PolicyKind {
    pub const DEPLOYABLE: [PolicyKind; 3] =
        [PolicyKind::Fcfs, PolicyKind::NoisySrpt, PolicyKind::VtcFair];

    pub fn short(&self) -> &'static str {
        match self {
            PolicyKind::Fcfs => "fcfs",
            PolicyKind::NoisySrpt => "noisy_srpt",
            PolicyKind::OracleSrpt => "oracle_srpt",
            PolicyKind::VtcFair => "vtc_fair",
        }
    }

    pub fn parse(s: &str) -> Option<PolicyKind> {
        match s {
            "fcfs" => Some(PolicyKind::Fcfs),
            "noisy_srpt" => Some(PolicyKind::NoisySrpt),
            "oracle_srpt" => Some(PolicyKind::OracleSrpt),
            "vtc_fair" => Some(PolicyKind::VtcFair),
            _ => None,
        }
    }

    pub fn build(&self) -> Box<dyn Policy> {
        match self {
            PolicyKind::Fcfs => Box::new(Fcfs),
            PolicyKind::NoisySrpt => Box::new(NoisyPredictedSrpt),
            PolicyKind::OracleSrpt => Box::new(OracleSrpt::default()),
            PolicyKind::VtcFair => Box::new(VtcFair::default()),
        }
    }
}
