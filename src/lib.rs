//! schedlab-rs — a vLLM-V1-mechanism LLM inference scheduler policy laboratory.
//!
//! See `projects/llm-scheduler.md` for the full scoping doc. The crate is
//! organized around a hard policy/mechanism boundary:
//!
//! - [`policy`] only *ranks* requests and sees only [`request::PolicyView`].
//! - [`mechanism`] owns the token budget, paged-KV admission, chunked prefill,
//!   and recompute preemption.
//! - [`cost`] is a pluggable per-step latency model; v1 ships several parametric
//!   families and reports conclusions across all of them.
//! - [`engine`] is a deterministic continuous-batching loop.

pub mod config;
pub mod cost;
pub mod engine;
pub mod kv;
pub mod mechanism;
pub mod metrics;
pub mod policy;
pub mod report;
pub mod request;
pub mod sim;
pub mod trace;

pub use config::{PredictionModel, RunConfig, Workload};
pub use cost::CostFamily;
pub use policy::PolicyKind;
pub use sim::{run_once, RunOutput};
