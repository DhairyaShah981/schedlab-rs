//! The deterministic discrete-event engine.
//!
//! Determinism is a *tested property*: for a fixed `(config, seed, policy,
//! cost model)`, the engine produces a byte-identical event stream and identical
//! metrics. The loop is intentionally simple — a step-driven continuous-batching
//! loop rather than a general event heap — because every scheduling decision in
//! vLLM V1 happens at iteration boundaries anyway.

use crate::config::RunConfig;
use crate::cost::CostModel;
use crate::kv::KvPool;
use crate::mechanism::Mechanism;
use crate::metrics::RunTelemetry;
use crate::policy::{Policy, SchedCtx};
use crate::request::{Phase, Request, RequestId};
use std::collections::HashMap;

pub struct Engine<'a> {
    reqs: HashMap<RequestId, Request>,
    /// (arrival_ns, id) sorted; index of next not-yet-arrived request.
    arrivals: Vec<(u64, RequestId)>,
    arr_idx: usize,
    kv: KvPool,
    mech: Mechanism,
    policy: Box<dyn Policy>,
    cost: &'a dyn CostModel,
    clock: u64,
    tel: RunTelemetry,
    step_count: u64,
    /// Optional event trace sink (id, kind, t_ns, tokens) for the trace viewer.
    pub event_log: Option<Vec<EventRecord>>,
}

#[derive(Clone, Copy, Debug)]
pub struct EventRecord {
    pub t_ns: u64,
    pub step: u64,
    pub kv_used: u32,
    pub kv_total: u32,
    pub resident: u32,
    pub waiting: u32,
    pub prefill_tokens: u32,
    pub decode_seqs: u32,
    pub preemptions: u32,
}

impl<'a> Engine<'a> {
    pub fn new(
        cfg: &RunConfig,
        reqs_vec: Vec<Request>,
        policy: Box<dyn Policy>,
        cost: &'a dyn CostModel,
        log_events: bool,
    ) -> Self {
        let mut reqs = HashMap::with_capacity(reqs_vec.len());
        let mut arrivals = Vec::with_capacity(reqs_vec.len());
        let mut tenant_weight = HashMap::new();
        for r in reqs_vec {
            arrivals.push((r.arrival_ns, r.id));
            tenant_weight.entry(r.tenant).or_insert(1.0);
            reqs.insert(r.id, r);
        }
        arrivals.sort_unstable();

        let tel = RunTelemetry {
            tenant_weight,
            ..RunTelemetry::default()
        };

        Engine {
            reqs,
            arrivals,
            arr_idx: 0,
            kv: KvPool::new(cfg.block_size, cfg.kv_blocks, cfg.watermark_frac),
            mech: Mechanism::new(cfg.max_num_batched_tokens, cfg.max_num_seqs),
            policy,
            cost,
            clock: 0,
            tel,
            step_count: 0,
            event_log: if log_events { Some(Vec::new()) } else { None },
        }
    }

    fn admit_arrivals(&mut self) {
        while self.arr_idx < self.arrivals.len() && self.arrivals[self.arr_idx].0 <= self.clock {
            let id = self.arrivals[self.arr_idx].1;
            if let Some(r) = self.reqs.get_mut(&id) {
                if r.phase == Phase::Pending {
                    r.phase = Phase::Waiting;
                }
            }
            self.arr_idx += 1;
        }
    }

    fn active_count(&self) -> usize {
        self.reqs
            .values()
            .filter(|r| r.phase == Phase::Waiting || r.is_resident())
            .count()
    }

    /// Run the simulation to completion (offline finite trace always drains).
    /// `max_steps` is a safety bound against pathological infeasible configs.
    pub fn run(&mut self, max_steps: u64) -> RunTelemetry {
        let mut consecutive_empty = 0u64;
        loop {
            self.admit_arrivals();

            if self.active_count() == 0 {
                if self.arr_idx >= self.arrivals.len() {
                    self.tel.drained = true;
                    break;
                }
                // idle gap: jump to the next arrival
                self.clock = self.arrivals[self.arr_idx].0;
                continue;
            }

            if self.step_count >= max_steps {
                self.tel.drained = false;
                break;
            }

            // Build policy-visible views over arrived, non-finished requests.
            let mut views = Vec::new();
            for r in self.reqs.values() {
                if r.phase == Phase::Waiting || r.is_resident() {
                    views.push(r.policy_view());
                }
            }
            // Stable order in so policies that don't fully sort stay deterministic.
            views.sort_by_key(|v| (v.arrival_ns, v.id));

            // Oracle hook (only the oracle policy consumes this).
            if self.policy.is_oracle() {
                let mut remaining = HashMap::new();
                for r in self.reqs.values() {
                    if r.phase == Phase::Waiting || r.is_resident() {
                        remaining.insert(r.id, r.oracle_remaining());
                    }
                }
                self.policy.set_oracle_remaining(&remaining);
            }

            let ctx = SchedCtx { now_ns: self.clock };
            let ranking = self.policy.rank(&views, &ctx);

            let plan = self
                .mech
                .step(&mut self.reqs, &mut self.kv, &ranking, self.clock);

            debug_assert!(self.kv.check_conservation(), "KV blocks must be conserved");

            if plan.stats.is_empty() {
                consecutive_empty += 1;
                // No forward progress: force-preempt the lowest-priority resident
                // to break a KV deadlock, or advance to the next arrival.
                if !self.force_progress(&ranking) {
                    if self.arr_idx < self.arrivals.len() {
                        self.clock = self.arrivals[self.arr_idx].0;
                    } else {
                        self.tel.drained = false;
                        break;
                    }
                }
                if consecutive_empty > self.reqs.len() as u64 + 8 {
                    self.tel.drained = false;
                    break;
                }
                continue;
            }
            consecutive_empty = 0;

            // Duration of this step from the cost model.
            let dt = self.cost.step_time_ns(&plan.stats).max(1);
            let new_clock = self.clock + dt;

            // Fairness service accounting: tokens processed per tenant this step.
            for e in &plan.entries {
                let tenant = self.reqs[&e.id].tenant;
                let toks = e.tokens as f64;
                *self.tel.tenant_service.entry(tenant).or_insert(0.0) += toks;
                self.policy.record_service(tenant, toks);
            }

            // Apply decode emissions at the end of the step.
            for e in &plan.entries {
                if !e.prefill {
                    let finished = {
                        let r = self.reqs.get_mut(&e.id).unwrap();
                        r.on_token_emitted(new_clock)
                    };
                    self.tel.total_tokens_generated += 1;
                    if finished {
                        self.kv.free(e.id);
                    }
                }
            }

            // Telemetry sample.
            self.tel.kv_util_sum += self.kv.utilization();
            self.tel.kv_util_samples += 1;
            self.record_backlog();

            if self.event_log.is_some() {
                let (resident, waiting) = self.count_states();
                let record = EventRecord {
                    t_ns: new_clock,
                    step: self.step_count,
                    kv_used: self.kv.used_blocks(),
                    kv_total: self.kv.total_blocks(),
                    resident,
                    waiting,
                    prefill_tokens: plan.stats.prefill_tokens,
                    decode_seqs: plan.stats.decode_seqs,
                    preemptions: plan.preempted.len() as u32,
                };
                if let Some(log) = self.event_log.as_mut() {
                    log.push(record);
                }
            }

            self.clock = new_clock;
            self.step_count += 1;
        }

        self.tel.sim_end_ns = self.clock;
        self.finalize_backlog();
        self.tel.clone()
    }

    fn count_states(&self) -> (u32, u32) {
        let mut resident = 0;
        let mut waiting = 0;
        for r in self.reqs.values() {
            match r.phase {
                Phase::Prefilling | Phase::Decoding => resident += 1,
                Phase::Waiting => waiting += 1,
                _ => {}
            }
        }
        (resident, waiting)
    }

    /// Track which tenants are simultaneously backlogged (have >=1 waiting or
    /// resident request) so fairness is measured over contended periods.
    fn record_backlog(&mut self) {
        let mut seen: Vec<u16> = Vec::new();
        for r in self.reqs.values() {
            if (r.phase == Phase::Waiting || r.is_resident()) && !seen.contains(&r.tenant) {
                seen.push(r.tenant);
            }
        }
        if seen.len() >= 2 {
            for t in seen {
                if !self.tel.backlogged_tenants.contains(&t) {
                    self.tel.backlogged_tenants.push(t);
                }
            }
        }
    }

    fn finalize_backlog(&mut self) {
        self.tel.backlogged_tenants.sort_unstable();
    }

    fn force_progress(&mut self, ranking: &[RequestId]) -> bool {
        for &id in ranking.iter().rev() {
            let r = self.reqs.get_mut(&id).unwrap();
            if r.is_resident() {
                // count other residents; only preempt if it would help someone else
                self.kv.free(id);
                r.phase = Phase::Waiting;
                r.kv_tokens = 0;
                r.preemptions += 1;
                return true;
            }
        }
        false
    }

    pub fn into_requests(self) -> HashMap<RequestId, Request> {
        self.reqs
    }

    pub fn requests(&self) -> &HashMap<RequestId, Request> {
        &self.reqs
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }
}
