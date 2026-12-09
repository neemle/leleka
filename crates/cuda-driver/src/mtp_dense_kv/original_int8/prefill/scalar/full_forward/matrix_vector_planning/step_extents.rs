//! The launch extents of one draft step that are computed from the model's widths: block counts of the grouped
//! expert kernels, the offsets inside the S2 scratch, and the hyper-connection kernel grids. The planners take them
//! from here so that one pure function, tested for both served models, decides what the kernels are launched with.

use super::super::DraftShape;
use super::OriginalMtpFullForward;

/// Rows one block of the grouped gate/up kernel covers (4 per warp, 8 warps).
const GATE_UP_ROWS_PER_BLOCK: usize = 32;
/// Rows one block of the grouped down kernel covers (8 per warp, 8 warps).
const DOWN_ROWS_PER_BLOCK: usize = 64;

/// What the draft step of one model is launched with, derived from its `DraftShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct StepExtents {
    /// Floats of the selected experts' gate and up rows, and of their activated hidden rows.
    pub(in super::super) gate_up_values: usize,
    pub(in super::super) hidden_values: usize,
    /// Q8_0 blocks of the hidden rows the down kernel reads.
    pub(in super::super) hidden_blocks: usize,
    /// Byte offsets of the requantized hidden rows and of their scales inside the S2 scratch.
    pub(in super::super) hidden_quantised_at: usize,
    pub(in super::super) hidden_scales_at: usize,
    /// Grid columns of the grouped gate/up and down kernels (the grid rows are the selected experts).
    pub(in super::super) gate_up_blocks: usize,
    pub(in super::super) down_blocks: usize,
    /// Dynamic shared bytes of the legacy router.
    pub(in super::super) router_shared_bytes: usize,
    /// Blocks of the shared expert activation (128 values each) and of the shared gate scale (128 values each).
    pub(in super::super) shared_activation_blocks: usize,
    pub(in super::super) shared_scale_blocks: usize,
    /// Blocks of the expert combine: the native kernel (256 values each) and the legacy one (128 each).
    pub(in super::super) native_combine_blocks: usize,
    pub(in super::super) legacy_combine_blocks: usize,
    /// Blocks that cover one residual (all hyper-connection streams) 256 values at a time.
    pub(in super::super) residual_blocks: usize,
    /// Blocks of the staged final GR: the 1280-wide projection (8 values per block) and the 4-way reduction.
    pub(in super::super) final_gr_up_blocks: usize,
    pub(in super::super) final_gr_reduce_blocks: usize,
    /// Blocks of the fused MLP GR: the down projection with its inject row, and the up projection.
    pub(in super::super) mlp_gr_down_blocks: usize,
    pub(in super::super) mlp_gr_up_blocks: usize,
    /// Dynamic shared bytes of the staged fused MLP GR.
    pub(in super::super) mlp_gr_staged_shared_bytes: usize,
}

impl StepExtents {
    pub(in super::super) fn of(shape: &DraftShape) -> Self {
        let (n, ff, used, experts) = (shape.n, shape.ff, shape.experts_used, shape.experts);
        let gate_up_values = used * 2 * ff;
        let hidden_blocks = used * ff / 32;
        Self {
            gate_up_values,
            hidden_values: used * ff,
            hidden_blocks,
            hidden_quantised_at: gate_up_values * 4,
            hidden_scales_at: gate_up_values * 4 + hidden_blocks * 34 + 16,
            gate_up_blocks: 2 * ff / GATE_UP_ROWS_PER_BLOCK,
            down_blocks: n / DOWN_ROWS_PER_BLOCK,
            router_shared_bytes: experts + experts * 8 + experts * 4,
            shared_activation_blocks: shape.shared_ff / 128,
            shared_scale_blocks: n / 128,
            native_combine_blocks: n / 256,
            legacy_combine_blocks: n / 128,
            residual_blocks: shape.hc_width() / 256,
            final_gr_up_blocks: shape.hc_width() / 8,
            final_gr_reduce_blocks: n / 256,
            mlp_gr_down_blocks: shape.hc_lr / 8 + 1,
            mlp_gr_up_blocks: n / 16,
            mlp_gr_staged_shared_bytes: 4 * n,
        }
    }
}

impl OriginalMtpFullForward<'_> {
    /// The launch extents of the served model's draft step.
    pub(in super::super) fn extents(&self) -> StepExtents {
        StepExtents::of(self.shape())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values the Flash-Next planners launched with before they were derived from the shape.
    #[test]
    fn flash_next_extents_are_the_former_literals() {
        let x = StepExtents::of(&DraftShape::FLASH_NEXT);
        assert_eq!((x.gate_up_values, x.hidden_values, x.hidden_blocks), (12800, 6400, 200));
        assert_eq!((x.hidden_quantised_at, x.hidden_scales_at), (51200, 51200 + 6816));
        assert_eq!((x.gate_up_blocks, x.down_blocks), (40, 40));
        assert_eq!(x.router_shared_bytes, 512 + 512 * 8 + 512 * 4);
        assert_eq!((x.shared_activation_blocks, x.shared_scale_blocks), (5, 20));
        assert_eq!((x.native_combine_blocks, x.legacy_combine_blocks), (10, 20));
        assert_eq!((x.residual_blocks, x.final_gr_up_blocks, x.final_gr_reduce_blocks), (40, 1280, 10));
        assert_eq!((x.mlp_gr_down_blocks, x.mlp_gr_up_blocks, x.mlp_gr_staged_shared_bytes), (41, 160, 10240));
    }

    /// Qwen4's draft layer has 2048-wide streams, 8 of 256 routed experts used, and a 512-wide feed-forward.
    #[test]
    fn qwen4_extents_follow_the_profile() {
        let s = DraftShape::QWEN4_35B;
        let x = StepExtents::of(&s);
        assert_eq!((x.gate_up_values, x.hidden_values, x.hidden_blocks), (8 * 2 * 512, 8 * 512, 128));
        assert_eq!((x.hidden_quantised_at, x.hidden_scales_at), (32768, 32768 + 128 * 34 + 16));
        assert_eq!((x.gate_up_blocks, x.down_blocks), (32, 32));
        assert_eq!((x.native_combine_blocks, x.legacy_combine_blocks), (8, 16));
        assert_eq!((x.residual_blocks, x.final_gr_up_blocks, x.final_gr_reduce_blocks), (32, 1024, 8));
        assert_eq!((x.mlp_gr_down_blocks, x.mlp_gr_up_blocks, x.mlp_gr_staged_shared_bytes), (33, 128, 8192));
    }

    /// Every launch extent is a whole number of what one block covers, for both models: a remainder would leave
    /// rows no block computes.
    #[test]
    fn every_extent_covers_its_rows_exactly() {
        for s in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
            assert_eq!((2 * s.ff) % GATE_UP_ROWS_PER_BLOCK, 0, "{s:?}");
            assert_eq!(s.n % DOWN_ROWS_PER_BLOCK, 0, "{s:?}");
            assert_eq!(s.shared_ff % 128, 0, "{s:?}");
            assert_eq!(s.n % 256, 0, "{s:?}");
            assert_eq!(s.hc_width() % 256, 0, "{s:?}");
            assert_eq!(s.hc_lr % 8, 0, "{s:?}");
            assert_eq!(s.n % 16, 0, "{s:?}");
            assert_eq!(s.ff % 32, 0, "{s:?}");
        }
    }

    /// The requantized hidden rows and their scales lie inside the S2 scratch role the arena gives them.
    #[test]
    fn the_s2_scratch_holds_the_requantized_hidden_rows() {
        for s in [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B] {
            let x = StepExtents::of(&s);
            let align16 = |bytes: usize| (bytes + 15) & !15;
            let scratch = x.gate_up_values * 4
                + align16(x.hidden_blocks * 34)
                + 2 * align16(x.hidden_blocks * 4)
                + align16(s.n / 32 * 4);
            assert!(x.hidden_quantised_at + x.hidden_blocks * 34 <= x.hidden_scales_at, "{s:?}");
            assert!(x.hidden_scales_at + x.hidden_blocks * 4 <= scratch, "{s:?}");
        }
    }
}
