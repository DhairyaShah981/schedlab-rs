//! Run configuration (serde-loadable) plus workload/prediction descriptors.

use serde::{Deserialize, Serialize};

/// Arrival + length distribution shape for a synthetic workload.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Workload {
    /// Poisson arrivals, lognormal-ish prompt/output.
    Poisson,
    /// Poisson arrivals, bimodal short/long outputs (SRPT starvation stress).
    Bimodal,
    /// Bursty arrivals (on/off), lognormal lengths.
    Bursty,
    /// Heavy-tailed (Pareto) output lengths.
    HeavyTail,
    /// Replay a real trace file (arrivals + prompt/output lengths from disk).
    /// Requires `trace_path`; `arrival_rate_rps`, if > 0, rescales the trace's
    /// timestamps to that mean rate so real workloads can be swept across load.
    Trace,
}

impl Workload {
    pub fn short(&self) -> &'static str {
        match self {
            Workload::Poisson => "poisson",
            Workload::Bimodal => "bimodal",
            Workload::Bursty => "bursty",
            Workload::HeavyTail => "heavy_tail",
            Workload::Trace => "trace",
        }
    }
    pub fn parse(s: &str) -> Option<Workload> {
        match s {
            "poisson" => Some(Workload::Poisson),
            "bimodal" => Some(Workload::Bimodal),
            "bursty" => Some(Workload::Bursty),
            "heavy_tail" => Some(Workload::HeavyTail),
            "trace" => Some(Workload::Trace),
            _ => None,
        }
    }
}

/// How the policy-visible `predicted_output_len` relates to the truth. The
/// deployable policies see only the prediction; error here is the single most
/// important experimental knob.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PredictionModel {
    /// Multiplicative lognormal noise sigma on the true length. 0 == perfect.
    pub rel_error_sigma: f64,
    /// Systematic multiplicative bias (1.0 == unbiased).
    pub bias: f64,
}

impl Default for PredictionModel {
    fn default() -> Self {
        PredictionModel {
            rel_error_sigma: 0.0,
            bias: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunConfig {
    pub seed: u64,
    pub workload: Workload,
    pub num_requests: u32,
    /// Mean arrival rate (requests/second). Drives load.
    pub arrival_rate_rps: f64,

    /// Path to a normalized trace CSV (`arrival_ns,prompt_tokens,output_tokens`
    /// with an optional `tenant` column). Only used when `workload == Trace`.
    #[serde(default)]
    pub trace_path: Option<String>,

    // length distribution knobs
    pub mean_prompt_tokens: f64,
    pub mean_output_tokens: f64,
    pub max_seq_len: u32,

    // prediction
    pub prediction: PredictionModel,

    // mechanism / KV
    pub block_size: u32,
    pub kv_blocks: u32,
    pub watermark_frac: f64,
    pub max_num_batched_tokens: u32,
    pub max_num_seqs: u32,

    // multi-tenant (fairness workloads)
    pub num_tenants: u16,
    /// Probability mass assigned to tenant 0 (the "aggressor"); the rest split
    /// the remaining tenants uniformly. 0.0 == uniform round-robin (no skew).
    /// Only active when `num_tenants > 1`.
    pub tenant_skew: f64,

    // SLOs (ns); 0 disables
    pub slo_ttft_ns: u64,
    pub slo_tpot_ns: u64,

    // measurement windowing (fraction of requests)
    pub warmup_frac: f64,
    pub drain_frac: f64,
}

impl Default for RunConfig {
    fn default() -> Self {
        RunConfig {
            seed: 1,
            workload: Workload::Poisson,
            num_requests: 2000,
            arrival_rate_rps: 20.0,
            trace_path: None,
            mean_prompt_tokens: 256.0,
            mean_output_tokens: 128.0,
            max_seq_len: 4096,
            prediction: PredictionModel::default(),
            block_size: 16,
            kv_blocks: 1024,
            watermark_frac: 0.05,
            max_num_batched_tokens: 2048,
            max_num_seqs: 64,
            num_tenants: 1,
            tenant_skew: 0.0,
            slo_ttft_ns: 500_000_000, // 500 ms
            slo_tpot_ns: 50_000_000,  // 50 ms/token
            warmup_frac: 0.1,
            drain_frac: 0.1,
        }
    }
}

impl RunConfig {
    /// The KV pool must hold at least one maximum-length sequence, otherwise a
    /// single request could be unschedulable (infeasible config). Callers should
    /// assert this at startup.
    pub fn kv_fits_one_max_seq(&self) -> bool {
        (self.kv_blocks as u64) * (self.block_size as u64) >= self.max_seq_len as u64
    }
}
