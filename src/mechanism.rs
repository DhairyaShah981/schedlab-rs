//! The common serving mechanism, identical across all policies.
//!
//! This is where vLLM-V1 semantics live: a unified per-iteration token budget,
//! decodes prioritized then chunked prefills filling the remaining budget,
//! paged-KV admission gated by a watermark, and **recompute** preemption (no
//! CPU swap). A policy only supplies a priority `ranking`; the mechanism turns
//! that ranking into a concrete, KV-feasible batch plan.

use crate::cost::BatchStats;
use crate::kv::KvPool;
use crate::request::{Phase, Request, RequestId};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug)]
pub struct StepEntry {
    pub id: RequestId,
    pub tokens: u32,
    pub prefill: bool,
}

#[derive(Clone, Debug, Default)]
pub struct StepPlan {
    pub entries: Vec<StepEntry>,
    pub preempted: Vec<RequestId>,
    pub stats: BatchStats,
}

#[derive(Clone, Copy, Debug)]
pub struct Mechanism {
    /// vLLM `max_num_batched_tokens`: the unified per-iteration token budget.
    pub max_num_batched_tokens: u32,
    /// vLLM `max_num_seqs`: cap on concurrently resident sequences.
    pub max_num_seqs: u32,
}

impl Mechanism {
    pub fn new(max_num_batched_tokens: u32, max_num_seqs: u32) -> Self {
        Mechanism {
            max_num_batched_tokens,
            max_num_seqs,
        }
    }

    /// Plan one engine step. Mutates the KV pool (reserving blocks) and advances
    /// the prefill progress of prefilling requests; decode emissions are applied
    /// later by the engine once the step duration is known. Returns the batch
    /// plan (per-request token allocation) and the list of requests preempted
    /// this step.
    pub fn step(
        &self,
        reqs: &mut HashMap<RequestId, Request>,
        kv: &mut KvPool,
        ranking: &[RequestId],
        _now_ns: u64,
    ) -> StepPlan {
        // ---- 1. admission: pull WAITING requests resident, in priority order ----
        let mut resident_count = reqs.values().filter(|r| r.is_resident()).count() as u32;
        for &id in ranking {
            let r = reqs.get_mut(&id).expect("ranking id must exist");
            if r.phase == Phase::Waiting && resident_count < self.max_num_seqs && kv.can_admit() {
                r.phase = Phase::Prefilling;
                resident_count += 1;
            }
        }

        let block_size = kv.block_size();
        let mut budget = self.max_num_batched_tokens;
        let mut entries: Vec<StepEntry> = Vec::new();
        let mut preempted: Vec<RequestId> = Vec::new();
        let mut has_entry: HashSet<RequestId> = HashSet::new();

        // ---- 2. decode phase (V1 prioritizes decodes) ----
        for &id in ranking {
            if budget == 0 {
                break;
            }
            let (resident, needs_prefill, kvt) = {
                let r = &reqs[&id];
                (r.is_resident(), r.needs_prefill(), r.kv_tokens)
            };
            if !resident || needs_prefill {
                continue;
            }
            // Need one more KV slot for the token about to be produced.
            if !kv.resize(id, kvt + 1, false) {
                if !self.free_blocks_by_preemption(
                    reqs,
                    kv,
                    ranking,
                    id,
                    &has_entry,
                    &mut preempted,
                ) {
                    continue; // cannot make room; this decode stalls this step
                }
                if !kv.resize(id, kvt + 1, false) {
                    continue;
                }
            }
            entries.push(StepEntry {
                id,
                tokens: 1,
                prefill: false,
            });
            has_entry.insert(id);
            budget -= 1;
        }

        // ---- 3. chunked-prefill phase fills the remaining budget ----
        for &id in ranking {
            if budget == 0 {
                break;
            }
            let (resident, needs_prefill) = {
                let r = &reqs[&id];
                (r.is_resident(), r.needs_prefill())
            };
            if !resident || !needs_prefill {
                continue;
            }
            let want = {
                let r = &reqs[&id];
                r.prefill_remaining().min(budget)
            };
            if want == 0 {
                continue;
            }
            // Allocate as many prefill tokens as KV permits, preempting the
            // lowest-priority residents if needed.
            loop {
                let kvt = reqs[&id].kv_tokens;
                let cap_tokens = (kv.blocks_held(id) + kv.free_blocks()) * block_size;
                let feasible = want.min(cap_tokens.saturating_sub(kvt));
                if feasible > 0 {
                    let ok = kv.resize(id, kvt + feasible, false);
                    debug_assert!(ok, "resize within computed capacity must succeed");
                    let r = reqs.get_mut(&id).unwrap();
                    r.kv_tokens += feasible;
                    if !r.needs_prefill() {
                        r.phase = Phase::Decoding;
                    }
                    entries.push(StepEntry {
                        id,
                        tokens: feasible,
                        prefill: true,
                    });
                    has_entry.insert(id);
                    budget -= feasible;
                    break;
                } else if !self.free_blocks_by_preemption(
                    reqs,
                    kv,
                    ranking,
                    id,
                    &has_entry,
                    &mut preempted,
                ) {
                    break; // cannot make room; stall this request
                }
            }
        }

        // ---- 4. batch statistics for the cost model ----
        let mut stats = BatchStats::default();
        for e in &entries {
            if e.prefill {
                stats.prefill_tokens += e.tokens;
            } else {
                stats.decode_seqs += 1;
            }
        }
        for r in reqs.values() {
            if r.is_resident() {
                stats.batch_seqs += 1;
                stats.resident_tokens += r.kv_tokens as u64;
                stats.max_context = stats.max_context.max(r.kv_tokens);
            }
        }

        StepPlan {
            entries,
            preempted,
            stats,
        }
    }

    /// Free KV by recompute-preempting the lowest-priority resident request that
    /// is not `protect_id` and has no entry this step. Returns whether one was
    /// preempted.
    fn free_blocks_by_preemption(
        &self,
        reqs: &mut HashMap<RequestId, Request>,
        kv: &mut KvPool,
        ranking: &[RequestId],
        protect_id: RequestId,
        has_entry: &HashSet<RequestId>,
        preempted: &mut Vec<RequestId>,
    ) -> bool {
        for &id in ranking.iter().rev() {
            if id == protect_id || has_entry.contains(&id) {
                continue;
            }
            let r = reqs.get_mut(&id).unwrap();
            if r.is_resident() {
                kv.free(id);
                r.phase = Phase::Waiting;
                r.kv_tokens = 0;
                r.preemptions += 1;
                preempted.push(id);
                return true;
            }
        }
        false
    }
}
