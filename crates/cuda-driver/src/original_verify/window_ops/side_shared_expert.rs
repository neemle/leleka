//! The shared expert on a side stream (upstream's shared-expert stream, forked once the doorbell is published).
//!
//! In the literal order the shared expert (convert, quantize, gate/up, SwiGLU, down, gate scalar, row scale) sits on
//! the capture stream between the doorbell and the routed experts, so their plan wait and VRAM experts start only
//! after it: the first routed expert starts 27.6 us after the doorbell, against 15.0 us in the vanilla graph. The
//! shared expert reads the layer's mixed activations and writes only its own scratch (`xq`, `sh_*`, `shared`); the
//! routed experts use `nat_xq` and their own buffers, and only the combine reads `shared`. So it forks from the
//! capture stream right after the doorbell and joins before the combine. The launches and their order are the
//! literal ones: the outputs are bitwise those of the in-line order, only the graph's dependency edges change.

use super::{OriginalVerifyWindowOps, Result, Rows};

impl<'ctx> OriginalVerifyWindowOps<'_, '_, 'ctx> {
    /// The shared expert runs on side stream 0 (not in a split window, as the other side branches).
    pub(super) fn side_shared(&self) -> bool {
        self.policy.side.shared_expert && self.groups == 1 && self.capture.has_side()
    }
    /// Fork the shared expert of `layer` off the capture stream.
    pub(super) fn issue_shared_expert_side(&mut self, layer: usize, rows: Rows, dec_batch: bool) -> Result<()> {
        self.capture.side_fork(0)?;
        self.plan_launch(|p| p.shared_expert(layer, rows, dec_batch))?;
        self.capture.side_end(0)
    }
}
