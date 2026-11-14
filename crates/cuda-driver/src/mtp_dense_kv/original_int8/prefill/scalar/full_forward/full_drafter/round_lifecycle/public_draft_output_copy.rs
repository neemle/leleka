//! Methods of `OriginalMtpDrafter`: `copy_public_draft_output`.
//! Split out of `round_lifecycle` to keep its files under the line limit.

use super::{CompletedOriginalMtpDraft, Error, OriginalMtpDrafter, Result};

impl<'ctx> OriginalMtpDrafter<'ctx> {
    pub(super) fn copy_public_draft_output(
        &self,
        completion: &CompletedOriginalMtpDraft<'ctx>,
        drafts: &mut [i32],
        mut probabilities: Option<&mut [f32]>,
    ) -> Result<()> {
        let count = completion.count();
        let extent = self.max_t.saturating_sub(1).max(1);
        if count == 0 || count > extent {
            return Err(Error::InvalidDriverValue("Original MTP draft count"));
        }
        for (j, token) in completion.ids().iter().enumerate() {
            drafts[j] = *token;
            if let Some(p) = probabilities.as_deref_mut() {
                p[j] = completion.probabilities()[j];
            }
        }
        for j in count..self.max_t.saturating_sub(1) {
            drafts[j] = 0;
            if let Some(p) = probabilities.as_deref_mut() {
                p[j] = 0.0;
            }
        }
        Ok(())
    }
}
