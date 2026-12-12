//! The Original MTP draft session: its INT8 ring owner and immutable checkpoint, construction from the shared ring
//! layout, and lending the ring to the draft producer. Only a matching target origin may borrow it; it never advances
//! target state.

use super::{
    CompletedOriginalMtpDraft, Context, Error, ModelBinding, MtpInt8Snapshot, MtpOriginalInt8, OriginalDraftCheckpoint,
    OriginalDraftSession, OriginalPromptTxn, QwenSession, Result, TargetStepOrigin, WindowOrigins, draft_driver_error,
};

impl OriginalDraftCheckpoint {
    /// Host bytes of the ring image (prefix-cache accounting; pages shared with neighbouring points are counted in
    /// full).
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        self.snapshot.encoded_bytes()
    }
}
impl<'ctx> OriginalDraftSession<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        let origin = session.target_origin()?;
        if origin.next_position() != 0
            || !binding.identity().matches(&session.binding)
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        let ring = context.mtp_original_int8(8).map_err(draft_driver_error)?;
        let snapshot = ring.empty_snapshot().map_err(draft_driver_error)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            origin,
            ring: Some(ring),
            snapshot,
            first_materialized: 0,
            failed: false,
            idle: false,
            refused: false,
        })
    }
    /// Literal MtpDrafter::init handoff.  The shared-layout constructor owns
    /// the physical INT8 state before it creates the scalar/full graph pair;
    /// this constructor preserves that owner instead of allocating a second
    /// independent ring for the same session.
    pub(in crate::qwen_forward) fn from_original_ring(
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        context: &'ctx Context<'ctx>,
        ring: MtpOriginalInt8<'ctx>,
    ) -> Result<Self> {
        let origin = session.target_origin()?;
        if origin.next_position() != 0
            || !binding.identity().matches(&session.binding)
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        ring.validate_context(context).map_err(draft_driver_error)?;
        let snapshot = ring.empty_snapshot().map_err(draft_driver_error)?;
        Ok(Self {
            binding: binding.identity(),
            context,
            origin,
            ring: Some(ring),
            snapshot,
            first_materialized: 0,
            failed: false,
            idle: false,
            refused: false,
        })
    }
    /// The ring stands on the target prefix: exactly, or, when the serve drafts nothing, anywhere on the same session
    /// (the ring then never moves after the prompt).
    fn stands_on(&self, origin: &TargetStepOrigin) -> bool {
        if self.idle {
            return self.origin.same_session(origin);
        }
        self.origin.same_prefix(origin) && (self.snapshot.next_position() as u64) >= origin.next_position()
    }
    /// Marks the policy of this serve as one that drafts nothing (an MTP chain of zero).
    pub(in crate::qwen_forward) fn set_idle(&mut self, idle: bool) {
        self.idle = idle;
    }
    /// The serve drafts nothing: the ring is not advanced after the prompt and is never read, so it may stand behind
    /// the target (a conversation resume after a generated reply leaves it at the end of the earlier prompt).
    pub(in crate::qwen_forward) fn is_idle(&self) -> bool {
        self.idle
    }
    /// The ring continues from `other`: the same prefix, or, for an idle ring, anywhere on the same session.
    pub(super) fn continues_from(&self, other: &TargetStepOrigin) -> bool {
        if self.idle { self.origin.same_session(other) } else { self.origin.same_prefix(other) }
    }
    /// A rollback of the draft stopped at a precondition and changed nothing: the ring is unusable for drafting until
    /// the reset to the empty prompt, but its device state and the target's are intact.
    pub(in crate::qwen_forward) fn mark_refused(&mut self) {
        self.failed = true;
        self.refused = true;
    }
    /// After an abort: when the draft's rollback only refused and the target rolled back, the ring is marked refused
    /// (healed by the reset to the empty prompt) and this returns true; otherwise nothing changes.
    pub(in crate::qwen_forward) fn settle_refusal(&mut self, target_failed: bool, draft_error: Option<&Error>) -> bool {
        let forgiven = super::published_first_materialized::draft_refusal_only(
            target_failed,
            draft_error,
            self.failed_by_device(),
        );
        if forgiven {
            self.mark_refused();
        }
        forgiven
    }
    /// Whether the draft is marked failed by a device error (as opposed to a refusal that only the reset heals).
    pub(in crate::qwen_forward) fn failed_by_device(&self) -> bool {
        self.failed && !self.refused
    }
    pub(super) fn validate(&self, binding: &ModelBinding, origin: &TargetStepOrigin) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity())
            || !self.stands_on(origin)
            || self.first_materialized > self.snapshot.next_position()
        {
            crate::bringup_trace!(
                "DBG draft.validate mismatch: binding_ok={} same_prefix={} snapshot_next={} target_next={} \
                 draft_origin_next={} first_materialized={}",
                self.binding.matches(&binding.identity()),
                self.origin.same_prefix(origin),
                self.snapshot.next_position(),
                origin.next_position(),
                self.origin.next_position(),
                self.first_materialized
            );
            return Err(Error::IdentityMismatch);
        }
        let ring = self.ring.as_ref().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        ring.validate_snapshot(&self.snapshot).map_err(draft_driver_error)
    }
    pub(in crate::qwen_forward) fn checkpoint(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
    ) -> Result<OriginalDraftCheckpoint> {
        let origin = session.target_origin()?;
        self.validate(binding, &origin)?;
        Ok(OriginalDraftCheckpoint {
            binding: self.binding.clone(),
            origin,
            snapshot: self.snapshot.clone(),
            first_materialized: self.first_materialized,
        })
    }
    /// Only the authentic target transaction can lend this canonical snapshot
    /// and its actual device owner to the draft producer.
    pub(in crate::qwen_forward) fn with_pending_ring<R>(
        &mut self,
        binding: &ModelBinding,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        execute: impl FnOnce(&mut MtpOriginalInt8<'ctx>, &MtpInt8Snapshot, usize) -> Result<R>,
    ) -> Result<R> {
        txn.check()?;
        self.validate(binding, &txn.phase.origin)?;
        let first_needed = usize::try_from(txn.end_position())
            .map_err(|_| Error::Overflow)?
            .saturating_sub(leleka_cuda_driver::MTP_ORIGINAL_WINDOW);
        let ring = self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        let result = execute(ring, &self.snapshot, first_needed);
        if ring.is_failed() || self.context.is_poisoned() {
            self.failed = true;
        }
        result
    }
    /// Verified serve rounds have no prompt transaction: their authoritative
    /// proof is the current target origin plus a completed verifier window.
    /// This lends the same canonical ring only while its physical snapshot
    /// exactly matches that target origin; an older or future draft cannot be
    /// presented as the current verification branch.
    pub(in crate::qwen_forward) fn with_current_ring<R>(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        execute: impl FnOnce(&mut MtpOriginalInt8<'ctx>, &MtpInt8Snapshot) -> Result<R>,
    ) -> Result<R> {
        let origin = session.target_origin()?;
        self.validate(binding, &origin)?;
        let ring = self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        let result = execute(ring, &self.snapshot);
        if ring.is_failed() || self.context.is_poisoned() {
            self.failed = true;
        }
        result
    }
    /// The ring is healthy and bound to this binding, prefix and context, and `committed` is the current target
    /// origin standing strictly after `before` on the same branch.
    fn check_transition(
        &self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        (before, committed): (&TargetStepOrigin, &TargetStepOrigin),
    ) -> Result<()> {
        if self.failed
            || !self.binding.matches(&binding.identity())
            || !self.origin.same_prefix(before)
            || !before.same_session(committed)
            || !std::ptr::eq(self.context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        // `before` belongs to the same surviving branch, whereas `committed`
        // is the only current target origin.  The prior position intentionally
        // differs after the verifier has published its accepted prefix.
        before.validate_projection_branch(session)?;
        committed.validate(session)?;
        if committed.next_position() <= before.next_position() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Lend the ring after its context and snapshot validate; a failed ring or poisoned context marks it failed.
    pub(super) fn run_validated_ring<R>(
        &mut self,
        execute: impl FnOnce(&mut MtpOriginalInt8<'ctx>, &MtpInt8Snapshot) -> Result<R>,
    ) -> Result<R> {
        let ring = self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        ring.validate_snapshot(&self.snapshot).map_err(draft_driver_error)?;
        let result = execute(ring, &self.snapshot);
        if ring.is_failed() || self.context.is_poisoned() {
            self.failed = true;
        }
        result
    }
    /// Literal generate.cpp ordering for a verified serve window: the target
    /// owner has already committed `a + 1` rows, while this independent MTP
    /// ring is still anchored at the pre-window snapshot.  A normal prompt
    /// loan cannot express that intentional position skew, so this transition
    /// requires both real origins explicitly.  It never advances target state.
    pub(in crate::qwen_forward) fn with_mtp_transition_ring<R>(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origins: WindowOrigins<'_>,
        execute: impl FnOnce(&mut MtpOriginalInt8<'ctx>, &MtpInt8Snapshot) -> Result<R>,
    ) -> Result<R> {
        self.check_transition(binding, session, (origins.before, origins.after))?;
        self.run_validated_ring(execute)
    }
    /// `with_mtp_transition_ring` for a draft LAUNCHED while the verifier's commit of `prospective` is enqueued and
    /// not yet published (generate.cpp enqueues the draft behind the commit): the session still stands exactly at
    /// `before`; `prospective` must be the same branch, further on. The completion is published only through
    /// `with_mtp_transition_ring` + `publish_mtp_completion` once the session holds `prospective`.
    pub(in crate::qwen_forward) fn with_mtp_launch_ring<R>(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origins: WindowOrigins<'_>,
        execute: impl FnOnce(&mut MtpOriginalInt8<'ctx>, &MtpInt8Snapshot) -> Result<R>,
    ) -> Result<R> {
        let WindowOrigins { before, after: prospective } = origins;
        if self.failed
            || !self.binding.matches(&binding.identity())
            || !self.origin.same_prefix(before)
            || !before.same_branch(prospective)
            || !std::ptr::eq(self.context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        before.validate(session)?;
        if prospective.next_position() <= before.next_position() {
            return Err(Error::IdentityMismatch);
        }
        self.run_validated_ring(execute)
    }
    /// Rebinds only the independent MTP ring after its fully drained source
    /// draft.  The target state was committed by the verifier beforehand; this
    /// is deliberately incapable of minting or modifying a target origin.
    pub(in crate::qwen_forward) fn publish_mtp_completion(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origins: WindowOrigins<'_>,
        completed: &CompletedOriginalMtpDraft<'ctx>,
    ) -> Result<()> {
        let WindowOrigins { before, after: committed } = origins;
        // The preceding graph replaced `self.snapshot` with its completed
        // speculative snapshot, so this publication must validate that new
        // physical current state directly. Re-entering the pre-graph loan
        // would incorrectly demand the old snapshot after a successful draft.
        self.check_transition(binding, session, (before, committed))?;
        let ring = self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        completed.validate_current(ring).map_err(draft_driver_error)?;
        self.origin = committed.clone();
        self.snapshot = completed.final_snapshot().clone();
        self.first_materialized = self.first_materialized.min(self.snapshot.next_position());
        Ok(())
    }
}
