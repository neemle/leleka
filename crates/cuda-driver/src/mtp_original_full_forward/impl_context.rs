//! Moved out of the parent module by STRA-338: impl Context.

#[allow(unused_imports)]
use super::*;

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
