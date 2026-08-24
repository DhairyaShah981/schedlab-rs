//! Request state machine and the anti-leakage `PolicyView`.
//!
//! The single most important invariant in this crate: a deployable [`Policy`]
//! never sees `actual_output_len`. That field is private to this module and is
//! only exposed through [`Request::oracle_remaining`], which the engine gates so
//! that only the oracle baseline may call it. Everything a policy is allowed to
//! know is projected into a [`PolicyView`], which structurally cannot carry the
//! true length.

pub type RequestId = u32;
pub type TenantId = u16;

/// Lifecycle phase of a request inside the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Not yet arrived (still in the future trace).
    Pending,
    /// Arrived, admitted or not, but currently holds no resident KV and needs
    /// (re)prefill before it can decode. Fresh arrivals and preempted requests
    /// are both `Waiting`.
    Waiting,
    /// Resident in the running set; `kv_tokens < prefill_target` so it is still
    /// prefilling (possibly chunked across steps).
    Prefilling,
    /// Resident and fully prefilled; emits one token per decode step.
    Decoding,
    /// `generated == actual_output_len`; KV freed.
    Finished,
}

/// A single inference request.
///
/// Token accounting is deliberately explicit (see the scoping doc): collapsing
/// these fields produces wrong TTFT/TPOT and wrong recompute behavior.
#[derive(Clone, Debug)]
pub struct Request {
    pub id: RequestId,
    pub tenant: TenantId,
    pub arrival_ns: u64,

    /// Prompt (input) length in tokens. Constant.
    pub prompt_tokens: u32,

    /// Ground-truth number of output tokens. **Hidden** from policies.
    actual_output_len: u32,

    /// Policy-visible prediction of the output length. May be wrong.
    pub predicted_output_len: u32,

    /// Per-request SLOs (0 == no SLO).
    pub slo_ttft_ns: u64,
    pub slo_tpot_ns: u64,

    // ---- runtime state ----
    pub phase: Phase,
    /// Output tokens emitted so far. Persists across preemption.
    pub generated: u32,
    /// Tokens with KV currently resident on device. 0 while `Waiting`.
    pub kv_tokens: u32,
    /// Number of recompute preemptions suffered.
    pub preemptions: u32,

    // ---- measurement ----
    pub first_token_ns: Option<u64>,
    pub finish_ns: Option<u64>,
    last_token_ns: Option<u64>,
    tpot_sum_ns: u128,
    tpot_count: u64,
}

impl Request {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: RequestId,
        tenant: TenantId,
        arrival_ns: u64,
        prompt_tokens: u32,
        actual_output_len: u32,
        predicted_output_len: u32,
        slo_ttft_ns: u64,
        slo_tpot_ns: u64,
    ) -> Self {
        Request {
            id,
            tenant,
            arrival_ns,
            prompt_tokens,
            actual_output_len: actual_output_len.max(1),
            predicted_output_len: predicted_output_len.max(1),
            slo_ttft_ns,
            slo_tpot_ns,
            phase: Phase::Pending,
            generated: 0,
            kv_tokens: 0,
            preemptions: 0,
            first_token_ns: None,
            finish_ns: None,
            last_token_ns: None,
            tpot_sum_ns: 0,
            tpot_count: 0,
        }
    }

    /// Total logical context that must be resident to continue decoding:
    /// prompt plus everything generated so far. On recompute preemption the KV
    /// is dropped but `generated` is retained, so the request must re-prefill
    /// this many tokens before it can emit token `generated + 1`.
    #[inline]
    pub fn prefill_target(&self) -> u32 {
        self.prompt_tokens + self.generated
    }

    /// Tokens still needing KV computed before this request can decode.
    #[inline]
    pub fn prefill_remaining(&self) -> u32 {
        self.prefill_target().saturating_sub(self.kv_tokens)
    }

    #[inline]
    pub fn needs_prefill(&self) -> bool {
        self.kv_tokens < self.prefill_target()
    }

    #[inline]
    pub fn is_resident(&self) -> bool {
        matches!(self.phase, Phase::Prefilling | Phase::Decoding)
    }

    /// Output tokens left to generate. **Oracle only** — the engine restricts
    /// who may call this so the invariant "policies cannot see true length"
    /// holds. Deployable policies must use `predicted_output_len` instead.
    #[inline]
    pub fn oracle_remaining(&self) -> u32 {
        self.actual_output_len.saturating_sub(self.generated)
    }

    #[inline]
    pub fn actual_output_len_for_reporting(&self) -> u32 {
        self.actual_output_len
    }

    /// Record one emitted token at time `now_ns`, updating TTFT/TPOT bookkeeping
    /// and the phase. Returns `true` if the request just finished.
    pub fn on_token_emitted(&mut self, now_ns: u64) -> bool {
        self.generated += 1;
        self.kv_tokens += 1;
        if self.first_token_ns.is_none() {
            self.first_token_ns = Some(now_ns);
        } else if let Some(prev) = self.last_token_ns {
            self.tpot_sum_ns += (now_ns - prev) as u128;
            self.tpot_count += 1;
        }
        self.last_token_ns = Some(now_ns);
        if self.generated >= self.actual_output_len {
            self.phase = Phase::Finished;
            self.finish_ns = Some(now_ns);
            true
        } else {
            self.phase = Phase::Decoding;
            false
        }
    }

    pub fn ttft_ns(&self) -> Option<u64> {
        self.first_token_ns.map(|t| t - self.arrival_ns)
    }

    pub fn e2e_ns(&self) -> Option<u64> {
        self.finish_ns.map(|t| t - self.arrival_ns)
    }

    /// Mean time-per-output-token (excludes the prefill→first-token gap).
    pub fn mean_tpot_ns(&self) -> Option<u64> {
        if self.tpot_count == 0 {
            None
        } else {
            Some((self.tpot_sum_ns / self.tpot_count as u128) as u64)
        }
    }

    /// Project into the policy-visible view. This is the anti-leakage boundary:
    /// the returned struct has no field carrying `actual_output_len`.
    pub fn policy_view(&self) -> PolicyView {
        PolicyView {
            id: self.id,
            tenant: self.tenant,
            arrival_ns: self.arrival_ns,
            prompt_tokens: self.prompt_tokens,
            predicted_output_len: self.predicted_output_len,
            generated: self.generated,
            kv_tokens: self.kv_tokens,
            resident: self.is_resident(),
            slo_ttft_ns: self.slo_ttft_ns,
            slo_tpot_ns: self.slo_tpot_ns,
        }
    }
}

/// Everything a deployable policy is permitted to observe about a request.
///
/// There is deliberately no `actual_output_len` here. `predicted_remaining`
/// uses the (possibly wrong) prediction; there is no way to recover the truth
/// from a `PolicyView`.
#[derive(Clone, Copy, Debug)]
pub struct PolicyView {
    pub id: RequestId,
    pub tenant: TenantId,
    pub arrival_ns: u64,
    pub prompt_tokens: u32,
    pub predicted_output_len: u32,
    pub generated: u32,
    pub kv_tokens: u32,
    pub resident: bool,
    pub slo_ttft_ns: u64,
    pub slo_tpot_ns: u64,
}

impl PolicyView {
    /// Predicted output tokens remaining. Never negative; if the request has
    /// already generated more than predicted, remaining is clamped to a small
    /// positive floor so it still sorts as "almost done".
    #[inline]
    pub fn predicted_remaining(&self) -> u32 {
        self.predicted_output_len
            .saturating_sub(self.generated)
            .max(1)
    }
}
