//! Context entry point original_mtp_full_forward: builds the full-forward MTP drafter program from retained weights.

use super::{Context, OriginalMtpFullForward, OriginalMtpRetainedFullWeights, Rc, Result};

impl<'ctx> Context<'ctx> {
    pub fn original_mtp_full_forward(
        &'ctx self,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
    ) -> Result<OriginalMtpFullForward<'ctx>> {
        OriginalMtpFullForward::new(self, weights, max_t, coupled)
    }
}
