//! The IQ1_M Gate/Up projection of the staged experts (layer 1 of the Qwen4-35B files). Neither ggml nor the
//! Original has a grouped MMQ for the format, so one dot kernel dequantizes it to half values and multiplies
//! half-rounded activations with float accumulation, as llama.cpp does for a format without MMQ; it takes the place
//! of the projection launch (and its fixup) and writes the same Gate/Up matrix of the staged group.

use super::{BOUNDS, Error, GU, GroupWidths, MmqFormat, OriginalMmqLayer, ROW_IDS, Result, WG, X, ffi, layout};
use crate::ffi::original_enqueue::Command;

/// Rows of the weight tile and columns of the activation tile of one block of the kernel.
const TILE_ROWS: u32 = 16;
const TILE_COLUMNS: u32 = 16;

/// Bytes of activations one launch reads: the hidden rows of the chunk. The `pairs` of a layer are its rows times
/// the routed experts per row, and every row id is below the row count. The bank's capacity is no measure of this:
/// on the prompt path the activations are the arena's, carved for the chunk's loan rung, which may be smaller.
fn activation_bytes(widths: GroupWidths, pairs: u32) -> usize {
    widths.hidden_bytes((pairs / widths.used()) as usize)
}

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
        let x = self.handle(X, 0, activation_bytes(w, self.total), 16)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QWEN4_35B;
    use crate::original_prefill_layout::{PrefillKvStage, PrefillLayoutOptions, PrefillPhase};

    /// The bytes of the Mixed activations in an arena carved for `rows` prompt rows of the Qwen4-35B shape.
    fn mixed_bytes(rows: usize) -> usize {
        let model = QWEN4_35B.geometry.dims();
        let options = PrefillLayoutOptions {
            model,
            capacity: rows,
            n_expert: model.experts,
            qsa_heads: model.heads,
            qsa_selection: model.selection(),
            qsa_max_blocks: 512,
            mmq_any: true,
            mmq_fallback: false,
            mmq_gu_max: 3_000_000,
            mmq_down_max: 1_500_000,
            max_expert_blob: 1 << 21,
            pinned_share: 1.0,
            stream_all_min: 1024,
            ring_override: None,
            gr_unfused: false,
            bf16x2: false,
            bf16x2_hc: false,
            kv_stage: PrefillKvStage::Int8 { rows: 4096, head_dim: model.head_dim, without_key: false },
            kv_stage_own: false,
        };
        options.carve().unwrap().span(PrefillPhase::Common, "mixed").unwrap().bytes
    }

    #[test]
    fn a_launch_reads_no_more_activations_than_the_loan_rung_of_its_chunk_holds() {
        let w = GroupWidths::of(QWEN4_35B.geometry.dims());
        // the rungs of the prompt loan ladder under a capacity of 8192 rows, and a chunk at each end of each
        for (rung, chunks) in [(512, [1, 512]), (2048, [513, 2048]), (8192, [2049, 8192])] {
            let held = mixed_bytes(rung);
            for rows in chunks {
                let read = activation_bytes(w, rows * w.used());
                assert_eq!(read, w.hidden_bytes(rows as usize), "rung {rung}, chunk of {rows} rows");
                assert!(read <= held, "rung {rung}, chunk of {rows} rows: reads {read} B of {held} B");
            }
        }
    }
}
