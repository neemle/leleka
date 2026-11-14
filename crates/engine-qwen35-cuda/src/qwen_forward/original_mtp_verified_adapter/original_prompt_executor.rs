//! The MTP drafting calls of `OriginalPromptExecutor` on a committed verifier window: launch the draft behind the
//! commit and finish it after the commit is published, the full draft, the first draft after the prompt, and the
//! draft sampling and history setters. Follows the source order verifier completion, target commit, draft; this
//! neither commits target state nor accepts tokens, and a draft is sealed into the receipt of the committed origin.

use super::{
    AcceptedWindow, CompletedOriginalMtpDraft, DraftLaunch, DraftTarget, Error, ModelBinding, MtpDraftOwners,
    NativeHeadSelection, OriginalCommittedMtpReceipt, OriginalLaunchedMtpDraft, OriginalMtpDraftReceipt,
    OriginalPromptExecutor, OriginalVerifyWindow, QwenSession, RepeatRowWindow, Result, SamplerParams,
    TargetStepOrigin, WindowOrigins, driver_error,
};

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// generate.cpp's order without the host wait between them: the verifier commit of `accepted_row + 1` rows is
    /// enqueued (`after` is its completion event, which the draft stream waits on the device) and the full MTP draft
    /// of the same completed window is enqueued behind it, while the session still stands at `before`. The same
    /// acceptance rules as `OriginalCommittedMtpReceipt::for_published_window`, with the published origin replaced by
    /// the one the commit will publish.
    pub(in crate::qwen_forward) fn launch_committing_mtp(
        &mut self,
        owners: MtpDraftOwners<'_, 'ctx>,
        accepted: AcceptedWindow<'ctx>,
        launch: DraftLaunch<'_, 'ctx>,
        min_p: f32,
    ) -> Result<OriginalLaunchedMtpDraft> {
        let MtpDraftOwners { binding, session, draft, policy } = owners;
        let DraftLaunch { before, after } = launch;
        self.admit_launch(&accepted.window, &accepted.selection, min_p)?;
        let prospective = self.launch_origin(session, &accepted.window, &before, accepted.accepted_row)?;
        before.validate(session)?;
        let actor = self.checked_mtp_actor(binding)?;
        let origins = WindowOrigins { before: &before, after: &prospective };
        draft.with_mtp_launch_ring(binding, session, origins, |ring, prior| {
            let target = DraftTarget { ring, prior, policy };
            actor.launch_draft_from_verifier(target, accepted, min_p, after).map_err(driver_error)
        })?;
        Ok(OriginalLaunchedMtpDraft { binding: binding.identity(), before, prospective })
    }
    pub(super) fn admit_launch(
        &self,
        window: &OriginalVerifyWindow<'ctx>,
        selection: &NativeHeadSelection,
        min_p: f32,
    ) -> Result<()> {
        window.validate_context(self.context).map_err(driver_error)?;
        window.validate_selection(selection).map_err(driver_error)?;
        if !min_p.is_finite() {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    /// The origin the enqueued commit will publish, after the window and the session agree on where it stands.
    pub(super) fn launch_origin(
        &self,
        session: &QwenSession<'ctx>,
        window: &OriginalVerifyWindow<'ctx>,
        before: &TargetStepOrigin,
        accepted_row: usize,
    ) -> Result<TargetStepOrigin> {
        let first = u64::try_from(window.first_position()).map_err(|_| Error::Overflow)?;
        let prospective = session.original_origin_after(accepted_row.checked_add(1).ok_or(Error::Overflow)?)?;
        let expected = first.checked_add(accepted_row as u64).and_then(|n| n.checked_add(1)).ok_or(Error::Overflow)?;
        if !std::ptr::eq(self.context, session.mtp_context()?)
            || accepted_row >= window.rows()
            || before.next_position() != first
            || prospective.next_position() != expected
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(prospective)
    }
    /// The second half of `launch_committing_mtp`, after the commit was published: the session must hold exactly the
    /// launched draft's prospective origin. Then the completion is published to the ring as `draft_committed_mtp` does.
    /// `while_gpu_drafts` is the host's work behind each draft step (it gets the draft ids known so far).
    pub(in crate::qwen_forward) fn finish_committing_mtp(
        &mut self,
        owners: MtpDraftOwners<'_, 'ctx>,
        launched: OriginalLaunchedMtpDraft,
        while_gpu_drafts: impl FnMut(&[i32]),
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        let MtpDraftOwners { binding, session, draft, policy } = owners;
        let committed = session.target_origin()?;
        if !launched.binding.matches(&binding.identity()) || !launched.prospective.same_prefix(&committed) {
            return Err(Error::IdentityMismatch);
        }
        let actor = self.mtp_actor(binding)?;
        let origins = WindowOrigins { before: &launched.before, after: &committed };
        let completed = draft.with_mtp_transition_ring(binding, session, origins, |ring, prior| {
            actor.finish_draft_from_verifier(ring, prior, (policy, while_gpu_drafts)).map_err(driver_error)
        })?;
        draft.publish_mtp_completion(binding, session, origins, &completed)?;
        Ok(OriginalMtpDraftReceipt { binding: binding.identity(), context: self.context, origin: committed, completed })
    }
    /// Literal source order: verifier completion -> target commit -> full MTP
    /// draft. This neither commits target state nor accepts tokens; both are
    /// already evidenced by `OriginalCommittedMtpReceipt`.  `max_drafts` and
    /// the coupled request/history come from the loaded actor (`set_max_drafts`,
    /// `set_draft_sampling`, `set_draft_history`), as in `MtpDrafter::draft`.
    pub(in crate::qwen_forward) fn draft_committed_mtp(
        &mut self,
        owners: MtpDraftOwners<'_, 'ctx>,
        receipt: OriginalCommittedMtpReceipt<'ctx>,
        min_p: f32,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        let MtpDraftOwners { binding, session, draft, policy } = owners;
        receipt.validate(binding, session, self.context)?;
        if !min_p.is_finite() {
            return Err(Error::InvalidDimension);
        }
        let actor = self.checked_mtp_actor(binding)?;
        let origins = WindowOrigins { before: &receipt.before, after: &receipt.committed };
        let completed = draft.with_mtp_transition_ring(binding, session, origins, |ring, prior| {
            let target = DraftTarget { ring, prior, policy };
            let (window, selection, accepted_row) = (receipt.window, receipt.selection, receipt.accepted_row);
            actor
                .draft_from_verifier(target, AcceptedWindow { window, selection, accepted_row }, min_p)
                .map_err(driver_error)
        })?;
        let owners = MtpDraftOwners { binding, session, draft, policy };
        self.publish_draft_receipt(owners, (&receipt.before, receipt.committed), completed)
    }
    /// generate.cpp `mtp.draft_first(o.spec, ss.R, x, p - 1, drafts, ...)`: the
    /// first round after the prompt, from the single-row verifier window of the
    /// final prompt seed (the Original repeat-row path), not `draft`'s catch-up.
    /// Same order and receipts as `draft_committed_mtp`; `rows` is `T`.
    pub(in crate::qwen_forward) fn draft_first_committed_mtp(
        &mut self,
        owners: MtpDraftOwners<'_, 'ctx>,
        receipt: OriginalCommittedMtpReceipt<'ctx>,
        rows: usize,
        min_p: f32,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        let MtpDraftOwners { binding, session, draft, policy } = owners;
        receipt.validate(binding, session, self.context)?;
        if !min_p.is_finite() || receipt.accepted_row != 0 || receipt.window.rows() != 1 {
            return Err(Error::InvalidDimension);
        }
        let actor = self.checked_mtp_actor(binding)?;
        let origins = WindowOrigins { before: &receipt.before, after: &receipt.committed };
        let completed = draft.with_mtp_transition_ring(binding, session, origins, |ring, prior| {
            let target = DraftTarget { ring, prior, policy };
            let window = RepeatRowWindow { window: receipt.window, selection: receipt.selection, rows };
            actor.draft_first_from_verifier(target, window, min_p).map_err(driver_error)
        })?;
        let owners = MtpDraftOwners { binding, session, draft, policy };
        self.publish_draft_receipt(owners, (&receipt.before, receipt.committed), completed)
    }
    /// The loaded actor, refused when its draft cap was never configured.
    pub(super) fn checked_mtp_actor(
        &mut self,
        binding: &ModelBinding,
    ) -> Result<&mut leleka_cuda_driver::OriginalMtpActor<'ctx>> {
        let actor = self.mtp_actor(binding)?;
        if actor.settings().max_drafts() < 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(actor)
    }
    /// Publishes the completed draft to the ring and seals it into the receipt of the committed origin.
    pub(super) fn publish_draft_receipt(
        &self,
        owners: MtpDraftOwners<'_, 'ctx>,
        (before, committed): (&TargetStepOrigin, TargetStepOrigin),
        completed: CompletedOriginalMtpDraft<'ctx>,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        let MtpDraftOwners { binding, session, draft, .. } = owners;
        draft.publish_mtp_completion(binding, session, WindowOrigins { before, after: &committed }, &completed)?;
        Ok(OriginalMtpDraftReceipt { binding: binding.identity(), context: self.context, origin: committed, completed })
    }
    /// `mtp.set_draft_sampling(req_sp)` (a no-op unless coupled setup succeeded).
    pub(in crate::qwen_forward) fn set_mtp_draft_sampling(
        &mut self,
        binding: &ModelBinding,
        params: &SamplerParams,
    ) -> Result<()> {
        self.mtp_actor(binding)?.set_draft_sampling(params);
        Ok(())
    }
    /// `mtp.set_draft_history(consumed, n, next)` before the next draft.
    pub(in crate::qwen_forward) fn set_mtp_draft_history(
        &mut self,
        binding: &ModelBinding,
        tail: &[i32],
        next: i32,
    ) -> Result<()> {
        self.mtp_actor(binding)?.set_draft_history(tail, next).map_err(driver_error)
    }
}
