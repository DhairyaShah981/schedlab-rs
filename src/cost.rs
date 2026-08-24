//! Pluggable per-step cost models.
//!
//! This is the crate's honesty valve. v1 makes **no** claim to predict real GPU
//! latency; instead it ships several *plausible* parametric families and reports
//! every scheduler conclusion across all of them (see `report.rs`). If a policy
//! ranking is stable across families it is labeled `stable`; if it flips it is
//! `conditional`. v2 (post-GPU calibration) replaces these with a fitted model.

use serde::{Deserialize, Serialize};

/// Aggregate description of the batch executed in one engine step. Cost models
/// consume only these summary statistics, never the requests themselves.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchStats {
    /// Total prompt/context tokens processed by (chunked) prefill this step.
    pub prefill_tokens: u32,
    /// Number of sequences emitting one decode token this step.
    pub decode_seqs: u32,
    /// Sum of resident context length across all running sequences (drives the
    /// memory-bandwidth term for decode in the context-aware family).
    pub resident_tokens: u64,
    /// Longest resident context this step (drives attention cost knees).
    pub max_context: u32,
    /// Number of sequences resident this step (prefill + decode).
    pub batch_seqs: u32,
}

impl BatchStats {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.prefill_tokens == 0 && self.decode_seqs == 0
    }
}

/// A per-step latency model. Deterministic and pure.
pub trait CostModel: Send + Sync {
    fn step_time_ns(&self, b: &BatchStats) -> u64;
    fn name(&self) -> &str;
}

/// Family A — linear in tokens. `base + a·prefill_tokens + b·decode_seqs`.
/// The simplest defensible model; ignores context-length effects entirely.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearTokens {
    pub base_ns: u64,
    pub ns_per_prefill_token: f64,
    pub ns_per_decode_seq: f64,
}

impl Default for LinearTokens {
    fn default() -> Self {
        // Millisecond regime: a decode round of a modest batch takes ~4-10ms and
        // prefill runs at a few thousand tokens/sec, so a single GPU sustains
        // tens of req/s — the range the sweep's arrival grid is built to cross.
        LinearTokens {
            base_ns: 4_000_000,
            ns_per_prefill_token: 120_000.0,
            ns_per_decode_seq: 150_000.0,
        }
    }
}

impl CostModel for LinearTokens {
    fn step_time_ns(&self, b: &BatchStats) -> u64 {
        let t = self.base_ns as f64
            + self.ns_per_prefill_token * b.prefill_tokens as f64
            + self.ns_per_decode_seq * b.decode_seqs as f64;
        t.max(1.0) as u64
    }
    fn name(&self) -> &str {
        "linear"
    }
}

/// Family B — context-aware. Adds a memory-bandwidth term proportional to the
/// resident context re-read every decode step, plus a prefill attention term
/// that grows with the longest context. This is the family that can *reorder*
/// policies relative to `LinearTokens`, which is exactly why we sweep it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextAware {
    pub base_ns: u64,
    pub ns_per_prefill_token: f64,
    pub ns_per_decode_seq: f64,
    /// ns per resident token re-read per decode step (memory bandwidth).
    pub ns_per_resident_token: f64,
    /// ns per (prefill_token · max_context) attention interaction, scaled down.
    pub ns_prefill_attention: f64,
}

impl Default for ContextAware {
    fn default() -> Self {
        // Adds a memory-bandwidth term proportional to total resident context, so
        // long-context batches get more expensive than the linear family predicts.
        // This is what reorders policies relative to `LinearTokens`.
        ContextAware {
            base_ns: 3_000_000,
            ns_per_prefill_token: 100_000.0,
            ns_per_decode_seq: 100_000.0,
            ns_per_resident_token: 1_000.0,
            ns_prefill_attention: 1.5,
        }
    }
}

impl CostModel for ContextAware {
    fn step_time_ns(&self, b: &BatchStats) -> u64 {
        let t = self.base_ns as f64
            + self.ns_per_prefill_token * b.prefill_tokens as f64
            + self.ns_per_decode_seq * b.decode_seqs as f64
            + self.ns_per_resident_token * b.resident_tokens as f64
            + self.ns_prefill_attention * (b.prefill_tokens as f64 * b.max_context as f64);
        t.max(1.0) as u64
    }
    fn name(&self) -> &str {
        "context_aware"
    }
}

impl ContextAware {
    /// Load a *calibrated* instance from JSON (the v2 output of
    /// `scripts/calibrate.py`). The functional form is identical to the
    /// parametric `context_aware` family; only the coefficients differ, so a
    /// calibrated model drops straight into the same engine and sweep.
    pub fn from_json_file(path: &str) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        serde_json::from_str(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

/// Family C — piecewise regime. A fixed per-step kernel-launch overhead plus a
/// throughput that degrades once the batch crosses a utilization knee (models
/// the compute-bound regime where adding more work stops being free).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PiecewiseRegime {
    pub launch_ns: u64,
    pub ns_per_prefill_token: f64,
    pub ns_per_decode_seq: f64,
    /// Total token throughput starts degrading past this many tokens/step.
    pub knee_tokens: u32,
    /// Extra ns per token processed beyond the knee.
    pub over_knee_penalty_ns: f64,
}

impl Default for PiecewiseRegime {
    fn default() -> Self {
        PiecewiseRegime {
            launch_ns: 4_000_000,
            ns_per_prefill_token: 120_000.0,
            ns_per_decode_seq: 140_000.0,
            knee_tokens: 1024,
            over_knee_penalty_ns: 40_000.0,
        }
    }
}

impl CostModel for PiecewiseRegime {
    fn step_time_ns(&self, b: &BatchStats) -> u64 {
        let work_tokens = b.prefill_tokens + b.decode_seqs;
        let mut t = self.launch_ns as f64
            + self.ns_per_prefill_token * b.prefill_tokens as f64
            + self.ns_per_decode_seq * b.decode_seqs as f64;
        if work_tokens > self.knee_tokens {
            t += self.over_knee_penalty_ns * (work_tokens - self.knee_tokens) as f64;
        }
        t.max(1.0) as u64
    }
    fn name(&self) -> &str {
        "piecewise"
    }
}

/// The v1 cost-model families, by short name. `report.rs` iterates all of these
/// so no single equation is ever treated as ground truth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostFamily {
    Linear,
    ContextAware,
    Piecewise,
}

impl CostFamily {
    pub const ALL: [CostFamily; 3] = [
        CostFamily::Linear,
        CostFamily::ContextAware,
        CostFamily::Piecewise,
    ];

    pub fn short(&self) -> &'static str {
        match self {
            CostFamily::Linear => "linear",
            CostFamily::ContextAware => "context_aware",
            CostFamily::Piecewise => "piecewise",
        }
    }

    pub fn parse(s: &str) -> Option<CostFamily> {
        match s {
            "linear" => Some(CostFamily::Linear),
            "context_aware" => Some(CostFamily::ContextAware),
            "piecewise" => Some(CostFamily::Piecewise),
            _ => None,
        }
    }

    pub fn build(&self) -> Box<dyn CostModel> {
        match self {
            CostFamily::Linear => Box::new(LinearTokens::default()),
            CostFamily::ContextAware => Box::new(ContextAware::default()),
            CostFamily::Piecewise => Box::new(PiecewiseRegime::default()),
        }
    }
}

/// Dimensional / monotonicity self-checks used by tests and the CLI `check`
/// subcommand: adding work must never make a step faster.
pub fn monotonic_self_check(model: &dyn CostModel) -> bool {
    let base = BatchStats {
        prefill_tokens: 10,
        decode_seqs: 4,
        resident_tokens: 400,
        max_context: 100,
        batch_seqs: 5,
    };
    let more_prefill = BatchStats {
        prefill_tokens: 20,
        ..base
    };
    let more_decode = BatchStats {
        decode_seqs: 8,
        resident_tokens: 800,
        batch_seqs: 9,
        ..base
    };
    let t0 = model.step_time_ns(&base);
    model.step_time_ns(&more_prefill) >= t0 && model.step_time_ns(&more_decode) >= t0
}
