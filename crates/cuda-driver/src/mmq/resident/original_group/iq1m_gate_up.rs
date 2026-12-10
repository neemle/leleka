//! The IQ1_M Gate/Up projection of the staged experts (layer 1 of the Qwen4-35B files). Neither ggml nor the
//! Original has a grouped MMQ for the format, so one dot kernel dequantizes it to half values and multiplies
//! half-rounded activations with float accumulation, as llama.cpp does for a format without MMQ; it takes the place
//! of the projection launch (and its fixup) and writes the same Gate/Up matrix of the staged group.

use super::{BOUNDS, Error, GU, GroupWidths, MmqFormat, OriginalMmqLayer, ROW_IDS, Result, WG, X, ffi, layout};
use crate::ffi::original_enqueue::Command;

/// Rows of the weight tile and columns of the activation tile of one block of the kernel.
const TILE_ROWS: u32 = 16;
const TILE_COLUMNS: u32 = 16;

impl<'layer, 'ctx> OriginalMmqLayer<'layer, 'ctx> {
    /// The launch of the staged experts' Gate/Up over the sorted pairs of the layer.
    pub(super) fn iq1m_gate_up_command(&self) -> Result<Command> {
        let b = self.bank()?;
        let function = b.iq1m_gate_up.ok_or(Error::UnsupportedProjection)?;
        let w = GroupWidths::active();
        let experts = self.staged as u32;
        let l = layout(MmqFormat::Iq1MGateUp, w.gate_up(), self.total, TILE_COLUMNS)?;
        let counts = &self.counts[self.next..self.next + self.staged];
        let widest = counts.iter().copied().max().ok_or(Error::InvalidProjectionShape)?;
        let weights = self.handle(WG, 0, l.raw_weight * self.staged, 4)?;
        let x = self.handle(X, 0, w.hidden_bytes(b.capacity as usize), 16)?;
        let ids = self.handle(ROW_IDS, 0, self.total as usize * 4, 4)?;
        let bounds = self.handle(BOUNDS, self.next * 4, (self.staged + 1) * 4, 4)?;
        let out = self.handle(GU, 0, l.output, 4)?;
        let args = ffi::MmqIq1MGateUpArguments::new(
            (weights, x, out),
            ffi::MmqGroupRouting { ids, bounds },
            (w.gate_up(), w.hidden(), experts),
        );
        let grid = (w.gate_up() / TILE_ROWS, widest.div_ceil(TILE_COLUMNS), experts);
        Ok(Command::Iq1MGateUp(function, grid, args))
    }
}
