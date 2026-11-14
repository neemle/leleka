//! Methods of `Context`: `original_mtp_full_forward`.
//! Split out of `full_forward` to keep its files under the line limit.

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
