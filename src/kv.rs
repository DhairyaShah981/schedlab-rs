//! Paged KV-cache block accountant.
//!
//! Models PagedAttention block allocation without any tensors: a fixed pool of
//! physical blocks, a per-request count of allocated blocks, and a watermark of
//! reserved-free blocks used to gate *admission* (not growth). The whole point
//! of this module in Rust is ownership discipline over an allocator: we use a
//! `HashMap<RequestId, u32>` of integer block counts rather than pointers, so
//! there is no aliasing and the conservation invariant is trivially checkable.

use crate::request::RequestId;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct KvPool {
    block_size: u32,
    total_blocks: u32,
    free_blocks: u32,
    /// Blocks kept in reserve; admission of a *new/preempted* request may not
    /// dip below this, but an already-resident request may grow into it (this
    /// is what forces preemption instead of a hard OOM under decode pressure).
    watermark_blocks: u32,
    alloc: HashMap<RequestId, u32>,
}

impl KvPool {
    pub fn new(block_size: u32, total_blocks: u32, watermark_frac: f64) -> Self {
        assert!(block_size >= 1, "block_size must be >= 1");
        let watermark_blocks = (total_blocks as f64 * watermark_frac).floor() as u32;
        KvPool {
            block_size,
            total_blocks,
            free_blocks: total_blocks,
            watermark_blocks: watermark_blocks.min(total_blocks),
            alloc: HashMap::new(),
        }
    }

    #[inline]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    #[inline]
    pub fn total_blocks(&self) -> u32 {
        self.total_blocks
    }

    #[inline]
    pub fn free_blocks(&self) -> u32 {
        self.free_blocks
    }

    #[inline]
    pub fn used_blocks(&self) -> u32 {
        self.total_blocks - self.free_blocks
    }

    #[inline]
    pub fn utilization(&self) -> f64 {
        self.used_blocks() as f64 / self.total_blocks as f64
    }

    /// Blocks required to hold `tokens` tokens.
    #[inline]
    pub fn blocks_for(&self, tokens: u32) -> u32 {
        tokens.div_ceil(self.block_size)
    }

    #[inline]
    pub fn blocks_held(&self, req: RequestId) -> u32 {
        *self.alloc.get(&req).unwrap_or(&0)
    }

    /// Can a **new/preempted** request be admitted holding at least one block
    /// without dipping below the watermark?
    #[inline]
    pub fn can_admit(&self) -> bool {
        self.free_blocks > self.watermark_blocks
    }

    /// Can request `req` grow to cover `new_token_total` tokens? `respect_watermark`
    /// should be true for admission and false for growth of a resident request.
    pub fn can_grow(&self, req: RequestId, new_token_total: u32, respect_watermark: bool) -> bool {
        let need = self.blocks_for(new_token_total);
        let have = self.blocks_held(req);
        if need <= have {
            return true;
        }
        let delta = need - have;
        let floor = if respect_watermark {
            self.watermark_blocks
        } else {
            0
        };
        self.free_blocks.saturating_sub(delta) >= floor || (delta <= self.free_blocks && floor == 0)
    }

    /// Grow (or shrink) `req`'s allocation to exactly cover `new_token_total`
    /// tokens. Returns `false` (no change) if growth is infeasible.
    pub fn resize(
        &mut self,
        req: RequestId,
        new_token_total: u32,
        respect_watermark: bool,
    ) -> bool {
        let need = self.blocks_for(new_token_total);
        let have = self.blocks_held(req);
        if need > have {
            let delta = need - have;
            let floor = if respect_watermark {
                self.watermark_blocks
            } else {
                0
            };
            if self.free_blocks < delta || self.free_blocks - delta < floor {
                return false;
            }
            self.free_blocks -= delta;
            *self.alloc.entry(req).or_insert(0) += delta;
        } else if need < have {
            let delta = have - need;
            self.free_blocks += delta;
            if need == 0 {
                self.alloc.remove(&req);
            } else {
                *self.alloc.entry(req).or_insert(0) -= delta;
            }
        }
        true
    }

    /// Release everything held by `req` (used on finish and on preemption).
    pub fn free(&mut self, req: RequestId) {
        if let Some(blocks) = self.alloc.remove(&req) {
            self.free_blocks += blocks;
        }
    }

    /// Conservation invariant: free + sum(allocated) == total. Cheap enough to
    /// assert every step in debug builds and in property tests.
    pub fn check_conservation(&self) -> bool {
        let allocated: u32 = self.alloc.values().sum();
        self.free_blocks + allocated == self.total_blocks
    }
}
