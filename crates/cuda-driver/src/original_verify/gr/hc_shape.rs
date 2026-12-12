//! The widths the hyper-connection and PLE kernels of one kernel set are compiled for, and every size, grid and scratch
//! offset derived from them.

use super::HC;
use crate::{Dims, Error, Result};
use leleka_model_profile::KERNEL_SETS;

/// Hidden width and low rank of one model shape; the stream count is the same in every set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginalHcShape {
    n: usize,
    lr: usize,
}

impl OriginalHcShape {
    /// The shape of `dims`, if kernels of it are compiled in.
    pub fn of(dims: Dims) -> Result<Self> {
        Self::compiled(dims.n, dims.hc, dims.hc_lr)
    }
    pub(super) fn compiled(n: usize, hc: usize, lr: usize) -> Result<Self> {
        let known = KERNEL_SETS.iter().map(|set| set.geometry.dims()).any(|d| (d.n, d.hc, d.hc_lr) == (n, hc, lr));
        if hc != HC || !known {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Self { n, lr })
    }
    pub const fn n(self) -> usize {
        self.n
    }
    pub const fn lr(self) -> usize {
        self.lr
    }
    /// Width of the residual: all streams of one row.
    pub const fn d(self) -> usize {
        HC * self.n
    }
    /// Blocks of the down projection: eight weight rows a block, plus one for the inject rows.
    pub(super) const fn down_blocks(self) -> u32 {
        (self.lr / 8) as u32 + 1
    }
    /// Blocks of the up projection: sixteen columns a block.
    pub(super) const fn up_blocks(self) -> u32 {
        (self.n / 16) as u32
    }
    /// Floats of one token one staged tile holds: half a stream.
    pub(super) const fn staged_tile(self) -> u32 {
        (self.n / 2) as u32
    }
    /// The plain down kernel's tile: half a stream on sm_75, a stream elsewhere. The entry names keep the widths of the
    /// first compiled shape.
    pub(super) const fn plain_tile(self, sm75: bool) -> u32 {
        if sm75 { self.staged_tile() } else { self.n as u32 }
    }
    pub const fn norm_bytes(self) -> usize {
        self.d() * 4
    }
    pub const fn down_bytes(self) -> usize {
        self.lr * self.d() * 2
    }
    pub const fn up_bytes(self) -> usize {
        self.d() * self.lr * 2
    }
    pub const fn inject_bytes(self) -> usize {
        HC * self.d() * 2
    }
    /// `5 * hc_dim + n_embd + hc` floats of `ple_block`'s workspace; the Q8 / bf16 images behind it are not used by the
    /// native path.
    pub const fn ple_scratch_bytes(self) -> usize {
        (5 * self.d() + self.n + HC) * 4
    }
    pub const fn ple_history_bytes(self) -> usize {
        9 * self.d() * 4
    }
    pub const fn ple_value_bytes(self) -> usize {
        self.n * self.n * 2
    }
    pub const fn ple_key_bf16_bytes(self) -> usize {
        self.d() * self.n * 2
    }
    pub const fn ple_norm_bytes(self) -> usize {
        self.d() * 4
    }
    pub const fn ple_conv_bytes(self) -> usize {
        4 * self.d() * 2
    }
    /// Offset of workspace slot `slot` (key, query, norm, gated, conv, value, in this order), in bytes.
    const fn scratch_slot(self, slot: usize) -> u64 {
        (slot * self.d() * 4) as u64
    }
    pub(super) const fn ple_scratch(self, base: u64) -> PleScratch {
        PleScratch {
            key: base + self.scratch_slot(0),
            query: base + self.scratch_slot(1),
            norm: base + self.scratch_slot(2),
            gated: base + self.scratch_slot(3),
            conv: base + self.scratch_slot(4),
            value: base + self.scratch_slot(5),
            gate: base + self.scratch_slot(5) + (self.n * 4) as u64,
        }
    }
}

/// The `ple_block` workspace addresses carved from the scratch base.
pub(super) struct PleScratch {
    pub(super) key: u64,
    pub(super) query: u64,
    pub(super) norm: u64,
    pub(super) gated: u64,
    pub(super) conv: u64,
    pub(super) value: u64,
    pub(super) gate: u64,
}
