//! The widths of the routed-expert layer the grouped prompt path runs, from the dims of the active kernel set: what the
//! former literals 2560 (hidden), 640 (feed-forward), 1280 (Gate and Up side by side) and 10 (experts per token) were.

use crate::Dims;

/// Hidden width, expert feed-forward width, routed experts per token and routed experts of one model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GroupWidths {
    hidden: usize,
    ff: usize,
    used: usize,
    experts: usize,
}

/// The kernels read the columns of a matrix in steps of this many values.
const COLUMN_STEP: usize = 512;
/// Values of one packed Q8 block.
const Q8_BLOCK: usize = 128;
/// Bytes of one packed Q8 block.
const Q8_BLOCK_BYTES: usize = 144;

impl GroupWidths {
    pub(crate) const fn of(dims: Dims) -> Self {
        Self { hidden: dims.n, ff: dims.ff, used: dims.experts_used, experts: dims.experts }
    }
    /// The widths of the kernel set the current context was opened with.
    pub(crate) fn active() -> Self {
        Self::of(crate::arch_ptx::active_kernel_set().geometry.dims())
    }
    /// Routed experts per token.
    pub(crate) const fn used(self) -> u32 {
        self.used as u32
    }
    /// Hidden width in values.
    pub(crate) const fn hidden(self) -> u32 {
        self.hidden as u32
    }
    /// Expert feed-forward width in values.
    pub(crate) const fn ff(self) -> u32 {
        self.ff as u32
    }
    /// Gate and Up side by side: twice the feed-forward width.
    pub(crate) const fn gate_up(self) -> u32 {
        2 * self.ff as u32
    }
    /// Bytes of `rows` rows of F32 hidden values.
    pub(crate) const fn hidden_bytes(self, rows: usize) -> usize {
        rows * self.hidden * 4
    }
    /// Bytes of `rows` rows of F32 feed-forward values.
    pub(crate) const fn ff_bytes(self, rows: usize) -> usize {
        rows * self.ff * 4
    }
    /// Bytes of `rows` rows of F32 Gate and Up values.
    pub(crate) const fn gate_up_bytes(self, rows: usize) -> usize {
        rows * 2 * self.ff * 4
    }
    /// Bytes of the Down outputs of one token: one hidden row per routed expert.
    pub(crate) const fn down_slots_bytes(self) -> usize {
        self.used * self.hidden * 4
    }
    /// Entries of the group bounds of `self.experts` experts: the bounds, then a 17-entry window per group of 16.
    pub(crate) const fn bounds_entries(self) -> usize {
        self.experts + 1 + self.experts.div_ceil(16) * 17
    }
    /// Packed Q8 blocks per token of a `columns`-wide activation.
    const fn q8_blocks(columns: usize) -> usize {
        columns.div_ceil(COLUMN_STEP) * COLUMN_STEP / Q8_BLOCK
    }
    /// Bytes of the packed Q8 of `rows` hidden-wide activations, with the zero tail.
    pub(crate) const fn hidden_q8_bytes(self, rows: usize) -> usize {
        rows * Self::q8_blocks(self.hidden) * Q8_BLOCK_BYTES + Q8_BLOCK * Q8_BLOCK_BYTES
    }
    /// Bytes of the packed Q8 of `rows` feed-forward-wide activations, with the zero tail.
    pub(crate) const fn ff_q8_bytes(self, rows: usize) -> usize {
        rows * Self::q8_blocks(self.ff) * Q8_BLOCK_BYTES + Q8_BLOCK * Q8_BLOCK_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn flash_next_keeps_the_literals_of_the_sealed_path() {
        let w = GroupWidths::of(FLASH_NEXT.geometry.dims());
        assert_eq!((w.hidden(), w.ff(), w.gate_up(), w.used()), (2560, 640, 1280, 10));
        let bytes = (w.hidden_bytes(1), w.ff_bytes(1), w.gate_up_bytes(1), w.down_slots_bytes());
        assert_eq!(bytes, (10240, 2560, 5120, 102_400));
        assert_eq!(w.bounds_entries(), 1057);
        assert_eq!((w.hidden_q8_bytes(10), w.ff_q8_bytes(10)), (10 * 20 * 144 + 128 * 144, 10 * 8 * 144 + 128 * 144));
    }

    #[test]
    fn qwen4_follows_its_dims() {
        let w = GroupWidths::of(QWEN4_35B.geometry.dims());
        assert_eq!((w.hidden(), w.ff(), w.gate_up(), w.used()), (2048, 512, 1024, 8));
        let bytes = (w.hidden_bytes(1), w.ff_bytes(1), w.gate_up_bytes(1), w.down_slots_bytes());
        assert_eq!(bytes, (8192, 2048, 4096, 65_536));
        assert_eq!(w.bounds_entries(), 257 + 16 * 17);
        assert_eq!((w.hidden_q8_bytes(8), w.ff_q8_bytes(8)), (8 * 16 * 144 + 128 * 144, 8 * 4 * 144 + 128 * 144));
    }
}
