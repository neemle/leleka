//! claude/verify-gdn-fused-kernels: what the three GDN `WindowOps` calls of a layer record
//! (`GdnFusedPolicy::stages`, `original_verify_window_gdn_fused.rs`). With both switches off every call records the
//! Original's kernel as before.

use super::gdn_fused::{GdnStages, GdnStep};
use super::{OriginalVerifyGdnStage, OriginalVerifyWindowOps, Result, Rows};

impl OriginalVerifyWindowOps<'_, '_, '_> {
    fn gdn_stages(&self) -> GdnStages {
        self.gdn.stages(self.side_gdn())
    }

    /// The Original's kernel (or the chain kernel) of one GDN stage.
    fn gdn_original_stage(&mut self, stage: OriginalVerifyGdnStage, layer: usize, rows: Rows) -> Result<()> {
        self.resources.base.journal.capture_layer_stage(stage, self.capture, layer, rows.begin..rows.end)
    }

    /// The a/b gates as a kernel of their own: the Original's, or the unrolled one of `GDN_AB_UNROLL`. Used by the
    /// ordinary call and by the side-stream branch.
    pub(super) fn gdn_alpha_beta_kernel(&mut self, layer: usize, rows: Rows) -> Result<()> {
        match self.gdn.separate_ab() {
            GdnStep::AbUnrolled => {
                self.resources.base.journal.capture_ab_unrolled(self.capture, layer, rows.begin..rows.end)
            }
            _ => self.gdn_original_stage(OriginalVerifyGdnStage::AlphaBeta, layer, rows),
        }
    }

    pub(super) fn gdn_conv_stage(&mut self, layer: usize, rows: Rows) -> Result<()> {
        match self.gdn_stages().conv {
            GdnStep::Skip => Ok(()), // the fused launch convolves
            _ => self.gdn_original_stage(OriginalVerifyGdnStage::Conv, layer, rows),
        }
    }

    pub(super) fn gdn_alpha_beta_stage(&mut self, layer: usize, rows: Rows) -> Result<()> {
        match self.gdn_stages().alpha_beta {
            GdnStep::Skip => Ok(()), // issued on side stream 0 by `issue_gdn_side`, or computed by the fused launch
            _ => self.gdn_alpha_beta_kernel(layer, rows),
        }
    }

    pub(super) fn gdn_recurrence_stage(&mut self, layer: usize, rows: Rows) -> Result<()> {
        if self.side_gdn() {
            // the recurrence reads the gates and the gate projection: the capture stream joins both branches
            self.capture.side_join(0)?;
            self.capture.side_join(1)?;
        }
        match self.gdn_stages().recurrence {
            GdnStep::Fused(gates) => {
                self.resources.base.journal.capture_fused_recurrence(self.capture, layer, rows.begin..rows.end, gates)
            }
            _ => self.gdn_original_stage(OriginalVerifyGdnStage::Recurrence, layer, rows),
        }
    }
}
