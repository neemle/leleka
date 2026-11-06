//! Moved out of the parent module by STRA-338.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpDraftReceipt<'ctx> {
    pub(in crate::qwen_forward) fn ids(&self) -> &[i32] {
        self.completed.ids()
    }
    pub(in crate::qwen_forward) fn probabilities(&self) -> &[f32] {
        self.completed.probabilities()
    }
    pub(in crate::qwen_forward) fn count(&self) -> usize {
        self.completed.count()
    }
    pub(in crate::qwen_forward) fn first_position(&self) -> usize {
        self.completed.first_position()
    }
    pub(in crate::qwen_forward) fn accepted_row(&self) -> usize {
        self.completed.accepted_row()
    }
    /// The next verifier may read these predictions only while the real target
    /// prefix still equals the commit that produced this draft. The MTP ring
    /// intentionally contains provisional catch-up cells past target position.
    pub(in crate::qwen_forward) fn validate_current(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
    ) -> Result<()> {
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, session.mtp_context()?) {
            return Err(Error::IdentityMismatch);
        }
        draft.with_mtp_current_ring(binding, session, &self.origin, |ring, _| {
            self.completed.validate_current(ring).map_err(driver_error)
        })
    }
}

impl<'ctx> OriginalVerifiedMtpReceipt<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        accepted_row: usize,
    ) -> Result<Self> {
        let before = session.target_origin()?;
        window.validate_context(context).map_err(driver_error)?;
        window.validate_selection(&selection).map_err(driver_error)?;
        let first = window.first_position();
        if !std::ptr::eq(context, session.mtp_context()?)
            || first != usize::try_from(before.next_position()).map_err(|_| Error::Overflow)?
            || accepted_row >= window.rows()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(Self { binding: binding.identity(), context, window, selection, before, first, accepted_row })
    }
    /// Must be called after the genuine verifier has committed exactly the
    /// source accept count through `QwenChunkTxn::publish_verified_joint`.
    /// The resulting `TargetStepProduct` rejects skipped, extra, manually
    /// advanced, or cross-branch target publication before MTP capture.
    pub(in crate::qwen_forward) fn after_target_commit(
        self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        committed_source: &TargetStepProduct,
    ) -> Result<OriginalCommittedMtpReceipt<'ctx>> {
        let committed = session.target_origin()?;
        let (_, source_position, _, source_origin) = committed_source.mtp_source(binding, session)?;
        self.before.validate_projection_branch(session)?;
        let expected =
            self.first.checked_add(self.accepted_row).and_then(|n| n.checked_add(1)).ok_or(Error::Overflow)?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, session.mtp_context()?)
            || !self.before.same_session(&committed)
            || !source_origin.same_prefix(&committed)
            || source_position.get().checked_add(1).ok_or(Error::Overflow)? != committed.next_position()
            || usize::try_from(committed.next_position()).map_err(|_| Error::Overflow)? != expected
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(OriginalCommittedMtpReceipt {
            binding: self.binding,
            context: self.context,
            window: self.window,
            selection: self.selection,
            before: self.before,
            committed,
            accepted_row: self.accepted_row,
        })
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
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        before: TargetStepOrigin,
        accepted_row: usize,
    ) -> Result<Self> {
        let committed = session.target_origin()?;
        window.validate_context(context).map_err(driver_error)?;
        window.validate_selection(&selection).map_err(driver_error)?;
        let first = u64::try_from(window.first_position()).map_err(|_| Error::Overflow)?;
        let expected = first.checked_add(accepted_row as u64).and_then(|n| n.checked_add(1)).ok_or(Error::Overflow)?;
        if !std::ptr::eq(context, session.mtp_context()?)
            || accepted_row >= window.rows()
            || !before.same_session(&committed)
            || before.next_position() != first
            || committed.next_position() != expected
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
        self.window.validate_context(context).map_err(driver_error)?;
        self.window.validate_selection(&self.selection).map_err(driver_error)?;
        let expected = self
            .window
            .first_position()
            .checked_add(self.accepted_row)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::Overflow)?;
        self.before.validate_projection_branch(session)?;
        self.committed.validate(session)?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(self.context, context)
            || !std::ptr::eq(context, session.mtp_context()?)
            || !self.before.same_session(&self.committed)
            || usize::try_from(self.committed.next_position()).map_err(|_| Error::Overflow)? != expected
            || self.accepted_row >= self.window.rows()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
