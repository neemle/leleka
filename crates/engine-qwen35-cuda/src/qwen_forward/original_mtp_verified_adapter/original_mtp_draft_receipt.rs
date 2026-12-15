//! Receipts that carry a verifier window into an MTP draft: the draft receipt (ids, probabilities, first position and
//! accepted row), the verified-window receipt before the target commit, and the published-window variant. A draft is
//! valid only while the real target prefix still equals the commit that produced it; skipped, extra or cross-branch
//! publication is refused before MTP capture.

use super::{
    Context, Error, ModelBinding, NativeHeadSelection, OriginalCommittedMtpReceipt, OriginalMtpDraftReceipt,
    OriginalVerifyWindow, QwenSession, Result, TargetStepOrigin, VerifiedWindow, driver_error,
};

impl<'ctx> OriginalMtpDraftReceipt<'ctx> {
    pub(in crate::qwen_forward) fn ids(&self) -> &[i32] {
        self.completed.ids()
    }
    pub(in crate::qwen_forward) fn probabilities(&self) -> &[f32] {
        self.completed.probabilities()
    }
    pub(in crate::qwen_forward) fn first_position(&self) -> usize {
        self.completed.first_position()
    }
    pub(in crate::qwen_forward) fn accepted_row(&self) -> usize {
        self.completed.accepted_row()
    }
}

impl<'ctx> OriginalCommittedMtpReceipt<'ctx> {
    /// The receipt of a completed verifier window whose accepted prefix the session ALREADY holds.
    /// The serve path publishes the session when the commit event completes (the accepted state is read
    /// back from the verifier then), so the draft is requested with the pre-window origin captured at
    /// `run` time and the session's current (committed) origin; nothing here advances either. Exactly the
    /// same acceptance rules as `after_target_commit`, without a `TargetStepProduct` (the native verifier
    /// has none): same session and branch, the window started where the session stood, and the session now
    /// stands exactly `accepted_row + 1` rows later.
    pub(in crate::qwen_forward) fn for_published_window(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        verified: VerifiedWindow<'ctx>,
        before: TargetStepOrigin,
    ) -> Result<Self> {
        let VerifiedWindow { window, selection, accepted_row } = verified;
        let committed = session.target_origin()?;
        check_window(&window, context, &selection)?;
        let (first, expected) = published_bounds(&window, accepted_row)?;
        if !std::ptr::eq(context, session.mtp_context()?)
            || accepted_row >= window.rows()
            || published_origins_foreign(&before, &committed, (first, expected))
        {
            return Err(Error::IdentityMismatch);
        }
        before.validate_projection_branch(session)?;
        Ok(Self { binding: binding.identity(), context, window, selection, before, committed, accepted_row })
    }
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &Context<'ctx>,
    ) -> Result<()> {
        let expected = self.checked_window_end(context)?;
        self.before.validate_projection_branch(session)?;
        self.committed.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || !std::ptr::eq(context, session.mtp_context()?)
            || self.committed_foreign(expected)?
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn checked_window_end(&self, context: &Context<'ctx>) -> Result<usize> {
        check_window(&self.window, context, &self.selection)?;
        window_end_row(self.window.first_position(), self.accepted_row)
    }
    fn committed_foreign(&self, expected: usize) -> Result<bool> {
        Ok(!self.before.same_session(&self.committed)
            || usize::try_from(self.committed.next_position()).map_err(|_| Error::Overflow)? != expected
            || self.accepted_row >= self.window.rows())
    }
}

fn check_window(
    window: &OriginalVerifyWindow<'_>,
    context: &Context<'_>,
    selection: &NativeHeadSelection,
) -> Result<()> {
    window.validate_context(context).map_err(driver_error)?;
    window.validate_selection(selection).map_err(driver_error)?;
    Ok(())
}
// The row count after `accepted_row` more rows from `first`, and one past it.
fn window_end_row(first: usize, accepted_row: usize) -> Result<usize> {
    first.checked_add(accepted_row).and_then(|n| n.checked_add(1)).ok_or(Error::Overflow)
}
fn published_origins_foreign(
    before: &TargetStepOrigin,
    committed: &TargetStepOrigin,
    (first, expected): (u64, u64),
) -> bool {
    !before.same_session(committed) || before.next_position() != first || committed.next_position() != expected
}
fn published_bounds(window: &OriginalVerifyWindow<'_>, accepted_row: usize) -> Result<(u64, u64)> {
    let first = u64::try_from(window.first_position()).map_err(|_| Error::Overflow)?;
    let expected = first.checked_add(accepted_row as u64).and_then(|n| n.checked_add(1)).ok_or(Error::Overflow)?;
    Ok((first, expected))
}
