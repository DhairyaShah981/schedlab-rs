//! Golden traces: hand-computed scenarios with a constant-time cost model, so
//! every timestamp is exactly predictable. If the mechanism's semantics drift,
//! these break.

#![allow(clippy::field_reassign_with_default)]

use schedlab_rs::config::RunConfig;
use schedlab_rs::cost::{BatchStats, CostModel};
use schedlab_rs::engine::Engine;
use schedlab_rs::policy::Fcfs;
use schedlab_rs::request::Request;

/// Every step costs exactly `ns`, independent of batch contents.
struct ConstCost(u64);
impl CostModel for ConstCost {
    fn step_time_ns(&self, _b: &BatchStats) -> u64 {
        self.0
    }
    fn name(&self) -> &str {
        "const"
    }
}

fn cfg(block_size: u32, kv_blocks: u32, max_batch_tokens: u32, max_seqs: u32) -> RunConfig {
    let mut c = RunConfig::default();
    c.block_size = block_size;
    c.kv_blocks = kv_blocks;
    c.watermark_frac = 0.0;
    c.max_num_batched_tokens = max_batch_tokens;
    c.max_num_seqs = max_seqs;
    c.max_seq_len = 64;
    c
}

fn req(id: u32, prompt: u32, output: u32) -> Request {
    // arrival 0, tenant 0, prediction == actual, no SLO
    Request::new(id, 0, 0, prompt, output, output, 0, 0)
}

/// Single request, prompt=4 fits in one prefill step, then 3 decode steps.
/// With 1000ns/step: prefill@1000, tok1@2000 (TTFT), tok2@3000, tok3@4000 (done).
#[test]
fn golden_single_request_timing() {
    let c = cfg(4, 100, 1000, 1);
    let cost = ConstCost(1000);
    let mut eng = Engine::new(&c, vec![req(0, 4, 3)], Box::new(Fcfs), &cost, false);
    eng.run(1000);
    let r = &eng.requests()[&0];
    assert_eq!(r.generated, 3, "must generate exactly output_len tokens");
    assert_eq!(r.first_token_ns, Some(2000), "TTFT step timing");
    assert_eq!(r.finish_ns, Some(4000), "e2e finish timing");
    assert_eq!(r.ttft_ns(), Some(2000));
    assert_eq!(eng.step_count(), 4, "1 prefill + 3 decode steps");
}

/// Chunked prefill: prompt=10 with a 4-token budget => 3 prefill chunks
/// (4,4,2) then 1 decode step. First token at step 4 => 4000ns.
#[test]
fn golden_chunked_prefill() {
    let c = cfg(2, 100, 4, 1);
    let cost = ConstCost(1000);
    let mut eng = Engine::new(&c, vec![req(0, 10, 1)], Box::new(Fcfs), &cost, false);
    eng.run(1000);
    let r = &eng.requests()[&0];
    assert_eq!(r.generated, 1);
    assert_eq!(r.first_token_ns, Some(4000), "3 prefill chunks + 1 decode");
    assert_eq!(eng.step_count(), 4);
}

/// KV pressure forces recompute preemption: pool holds 8 tokens (2 blocks x 4),
/// two requests each needing up to 6 tokens cannot both stay resident, so at
/// least one is preempted. Both must still finish and generate the right count.
#[test]
fn golden_recompute_preemption() {
    let c = cfg(4, 2, 1000, 2); // capacity = 8 tokens
    let cost = ConstCost(1000);
    let reqs = vec![req(0, 4, 2), req(1, 4, 2)];
    let mut eng = Engine::new(&c, reqs, Box::new(Fcfs), &cost, false);
    eng.run(10_000);
    let total_preemptions: u32 = eng.requests().values().map(|r| r.preemptions).sum();
    assert!(
        total_preemptions > 0,
        "tight KV must trigger at least one recompute preemption"
    );
    for r in eng.requests().values() {
        assert_eq!(
            r.generated, 2,
            "every request finishes its output despite preemption"
        );
        assert!(r.finish_ns.is_some());
    }
}

/// A fresh request's prefill target is the prompt; after G tokens are generated
/// and it is preempted, its prefill target becomes prompt+G (recompute cost of
/// regenerating the KV for already-emitted tokens).
#[test]
fn recompute_reprefills_generated_tokens() {
    let mut r = req(0, 4, 10);
    assert_eq!(r.prefill_target(), 4);
    // simulate: prefill done + 3 tokens emitted
    r.kv_tokens = 4;
    r.on_token_emitted(100);
    r.on_token_emitted(200);
    r.on_token_emitted(300);
    assert_eq!(r.generated, 3);
    assert_eq!(r.prefill_target(), 7, "prompt(4) + generated(3)");
    // preemption drops KV
    r.kv_tokens = 0;
    assert_eq!(
        r.prefill_remaining(),
        7,
        "must re-prefill prompt + generated"
    );
}
