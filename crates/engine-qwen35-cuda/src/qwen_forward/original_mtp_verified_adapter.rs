//! Typed bridge from a completed native verifier window to Original MTP.
//! `generate.cpp` commits the accepted target rows before it asks MTP to draft
//! again. These receipts encode that order, so a pre-commit verifier window
//! cannot accidentally launch a draft against an unpublished target branch.

use super::{
    contract::{Error, Result},
    executor::{TargetStepProduct, original_prompt::OriginalPromptExecutor},
    session::{QwenSession, TargetStepOrigin, original_prompt::draft::OriginalDraftSession},
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, ModelBinding};
use leleka_cuda_driver::{
    CompletedOriginalMtpDraft, Context, NativeHeadSelection, OriginalGpuEvent, OriginalMtpFullPolicy,
    OriginalVerifyWindow, SamplerParams,
};

/// One completed `Verifier::run` receipt, before the target commit. It owns
/// the actual residual window and sampled target rows; the caller may only
/// transform it into `OriginalCommittedMtpReceipt` after verifier commit has
/// advanced the real target session.
pub(in crate::qwen_forward) struct OriginalVerifiedMtpReceipt<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    window: OriginalVerifyWindow<'ctx>,
    selection: NativeHeadSelection,
    before: TargetStepOrigin,
    first: usize,
    accepted_row: usize,
}

/// The same physical verifier window after its target `commit(a + 1)`.
/// Target publication belongs to the verifier owner; this is a validation
/// receipt, not a target-state mutator.
pub(in crate::qwen_forward) struct OriginalCommittedMtpReceipt<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    window: OriginalVerifyWindow<'ctx>,
    selection: NativeHeadSelection,
    before: TargetStepOrigin,
    committed: TargetStepOrigin,
    accepted_row: usize,
}

/// Completed source draft kept as one opaque receipt. Prediction IDs,
/// probabilities, physical MTP snapshot, and the exact committed target
/// branch remain inseparable until the next target verifier consumes it.
pub(in crate::qwen_forward) struct OriginalMtpDraftReceipt<'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    origin: TargetStepOrigin,
    completed: CompletedOriginalMtpDraft<'ctx>,
}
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
    fn validate(&self, binding: &ModelBinding, session: &QwenSession<'ctx>, context: &Context<'ctx>) -> Result<()> {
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

/// A draft launched behind an enqueued, not yet published commit (`launch_committing_mtp`). It names the branch the
/// session stood on and the one the commit publishes; `finish_committing_mtp` completes it only once the session
/// holds exactly that second origin.
pub(in crate::qwen_forward) struct OriginalLaunchedMtpDraft {
    binding: BindingIdentity,
    before: TargetStepOrigin,
    prospective: TargetStepOrigin,
}

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// generate.cpp's order without the host wait between them: the verifier commit of `accepted_row + 1` rows is
    /// enqueued (`after` is its completion event, which the draft stream waits on the device) and the full MTP draft
    /// of the same completed window is enqueued behind it, while the session still stands at `before`. The same
    /// acceptance rules as `OriginalCommittedMtpReceipt::for_published_window`, with the published origin replaced by
    /// the one the commit will publish.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn launch_committing_mtp(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        before: TargetStepOrigin,
        accepted_row: usize,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
        after: Option<&mut OriginalGpuEvent<'ctx>>,
    ) -> Result<OriginalLaunchedMtpDraft> {
        self.admit_launch(&window, &selection, min_p)?;
        let prospective = self.launch_origin(session, &window, &before, accepted_row)?;
        before.validate(session)?;
        let actor = self.checked_mtp_actor(binding)?;
        draft.with_mtp_launch_ring(binding, session, &before, &prospective, |ring, prior| {
            actor
                .launch_draft_from_verifier(ring, prior, window, selection, accepted_row, min_p, policy, after)
                .map_err(driver_error)
        })?;
        Ok(OriginalLaunchedMtpDraft { binding: binding.identity(), before, prospective })
    }
    fn admit_launch(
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
    fn launch_origin(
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
    pub(in crate::qwen_forward) fn finish_committing_mtp(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
        launched: OriginalLaunchedMtpDraft,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        let committed = session.target_origin()?;
        if !launched.binding.matches(&binding.identity()) || !launched.prospective.same_prefix(&committed) {
            return Err(Error::IdentityMismatch);
        }
        let actor = self.mtp_actor(binding)?;
        let completed =
            draft.with_mtp_transition_ring(binding, session, &launched.before, &committed, |ring, prior| {
                actor.finish_draft_from_verifier(ring, prior, policy).map_err(driver_error)
            })?;
        draft.publish_mtp_completion(binding, session, &launched.before, &committed, &completed)?;
        Ok(OriginalMtpDraftReceipt { binding: binding.identity(), context: self.context, origin: committed, completed })
    }
    /// Literal source order: verifier completion -> target commit -> full MTP
    /// draft. This neither commits target state nor accepts tokens; both are
    /// already evidenced by `OriginalCommittedMtpReceipt`.  `max_drafts` and
    /// the coupled request/history come from the loaded actor (`set_max_drafts`,
    /// `set_draft_sampling`, `set_draft_history`), as in `MtpDrafter::draft`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn draft_committed_mtp(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
        receipt: OriginalCommittedMtpReceipt<'ctx>,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        receipt.validate(binding, session, self.context)?;
        if !min_p.is_finite() {
            return Err(Error::InvalidDimension);
        }
        let actor = self.checked_mtp_actor(binding)?;
        let completed =
            draft.with_mtp_transition_ring(binding, session, &receipt.before, &receipt.committed, |ring, prior| {
                actor
                    .draft_from_verifier(
                        ring,
                        prior,
                        receipt.window,
                        receipt.selection,
                        receipt.accepted_row,
                        min_p,
                        policy,
                    )
                    .map_err(driver_error)
            })?;
        self.publish_draft_receipt(binding, session, draft, (&receipt.before, receipt.committed), completed)
    }
    /// generate.cpp `mtp.draft_first(o.spec, ss.R, x, p - 1, drafts, ...)`: the
    /// first round after the prompt, from the single-row verifier window of the
    /// final prompt seed (the Original repeat-row path), not `draft`'s catch-up.
    /// Same order and receipts as `draft_committed_mtp`; `rows` is `T`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn draft_first_committed_mtp(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
        receipt: OriginalCommittedMtpReceipt<'ctx>,
        rows: usize,
        min_p: f32,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        receipt.validate(binding, session, self.context)?;
        if !min_p.is_finite() || receipt.accepted_row != 0 || receipt.window.rows() != 1 {
            return Err(Error::InvalidDimension);
        }
        let actor = self.checked_mtp_actor(binding)?;
        let completed =
            draft.with_mtp_transition_ring(binding, session, &receipt.before, &receipt.committed, |ring, prior| {
                actor
                    .draft_first_from_verifier(ring, prior, receipt.window, receipt.selection, rows, min_p, policy)
                    .map_err(driver_error)
            })?;
        self.publish_draft_receipt(binding, session, draft, (&receipt.before, receipt.committed), completed)
    }
    /// The loaded actor, refused when its draft cap was never configured.
    fn checked_mtp_actor(&mut self, binding: &ModelBinding) -> Result<&mut leleka_cuda_driver::OriginalMtpActor<'ctx>> {
        let actor = self.mtp_actor(binding)?;
        if actor.settings().max_drafts() < 0 {
            return Err(Error::InvalidDimension);
        }
        Ok(actor)
    }
    /// Publishes the completed draft to the ring and seals it into the receipt of the committed origin.
    fn publish_draft_receipt(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        draft: &mut OriginalDraftSession<'ctx>,
        (before, committed): (&TargetStepOrigin, TargetStepOrigin),
        completed: CompletedOriginalMtpDraft<'ctx>,
    ) -> Result<OriginalMtpDraftReceipt<'ctx>> {
        draft.publish_mtp_completion(binding, session, before, &committed, &completed)?;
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

fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match error {
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape
        | leleka_cuda_driver::Error::InvalidSize
        | leleka_cuda_driver::Error::InvalidProjectionShape => Error::InvalidDimension,
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::UnsupportedQwenOperation => Error::Unsupported(super::contract::Stage::Session),
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        _ => Error::CudaExecution,
    }
}
