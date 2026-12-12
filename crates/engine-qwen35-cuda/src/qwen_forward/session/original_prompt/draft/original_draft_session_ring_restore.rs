//! Publication and rollback of the draft ring: the receipt check of a completed MTP window, restore to a checkpoint,
//! reset to the empty prompt, conversation resume and rebinding to the target branch. An uncertain restore poisons
//! the owner.

use super::{
    CompletedDraftKv, DenseWeightCache, Error, ModelBinding, MtpInt8Snapshot, MtpOriginalInt8, OriginalDraftCheckpoint,
    OriginalDraftPublication, OriginalDraftSession, OriginalPromptTxn, QwenSession, Result, TargetStepOrigin,
    draft_driver_error, published_first_materialized, window_refused,
};

impl<'ctx> OriginalDraftSession<'ctx> {
    /// A completed MTP receipt is valid only for the exact committed target
    /// branch that produced it.  Its ring may extend beyond target position
    /// with provisional catch-up cells, which is why `with_current_ring` is
    /// intentionally not used here.
    pub(in crate::qwen_forward) fn with_mtp_current_ring<R>(
        &mut self,
        binding: &ModelBinding,
        session: &QwenSession<'ctx>,
        origin: &TargetStepOrigin,
        execute: impl FnOnce(&mut MtpOriginalInt8<'ctx>, &MtpInt8Snapshot) -> Result<R>,
    ) -> Result<R> {
        if self.failed
            || !self.binding.matches(&binding.identity())
            || !self.continues_from(origin)
            || !std::ptr::eq(self.context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        origin.validate(session)?;
        self.run_validated_ring(execute)
    }
    /// A publication matches the completed draft: next position at the prompt end, a materialized window that
    /// still fits, and the same owner as the retained snapshot.
    fn check_publication(
        &self,
        completed: &CompletedDraftKv,
        (start, end): (usize, usize),
        first_materialized: usize,
    ) -> Result<()> {
        if completed.next_position() != end
            || end == 0
            || window_refused(self.idle, first_materialized, end, leleka_cuda_driver::MTP_ORIGINAL_WINDOW)
            || !completed.owner_id().same_owner(&self.snapshot.owner_id())
        {
            crate::bringup_trace!(
                "DBG draft.prepare_publication refused: start={start} end={end} completed_next={} completed_first={} \
                 prior_first={} prior_next={} lower={first_materialized} same_owner={}",
                completed.next_position(),
                completed.first_materialized(),
                self.first_materialized,
                self.snapshot.next_position(),
                completed.owner_id().same_owner(&self.snapshot.owner_id())
            );
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn prepare_publication<'a>(
        &'a mut self,
        binding: &ModelBinding,
        txn: &OriginalPromptTxn<'_, 'ctx>,
        completed: &CompletedDraftKv,
    ) -> Result<OriginalDraftPublication<'a, 'ctx>> {
        self.validate(binding, &txn.phase.origin)?;
        let ring = self.ring.as_ref().ok_or(Error::IdentityMismatch)?;
        completed.validate_current(ring).map_err(draft_driver_error)?;
        let end = usize::try_from(txn.end_position()).map_err(|_| Error::Overflow)?;
        let start = usize::try_from(txn.start_position()).map_err(|_| Error::Overflow)?;
        let first_materialized = published_first_materialized(
            self.first_materialized,
            self.snapshot.next_position(),
            start,
            completed.first_materialized(),
            end,
        );
        self.check_publication(completed, (start, end), first_materialized)?;
        let snapshot = completed.snapshot_after(end - 1).map_err(draft_driver_error)?;
        ring.validate_snapshot(&snapshot).map_err(draft_driver_error)?;
        Ok(OriginalDraftPublication { owner: self, snapshot, first_materialized })
    }
    /// Roll the physical ring back to `snapshot`; an uncertain restore poisons this owner.
    fn restore_ring(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        snapshot: &MtpInt8Snapshot,
    ) -> Result<()> {
        let context = dense.retained_context(binding, self.context)?;
        let mut workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let result = self
            .ring
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .restore(&mut workspace, snapshot)
            .map_err(draft_driver_error);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    /// All physical restores are attempted by the coupled target owner. An
    /// uncertain ring restore poisons this owner even when target rollback works.
    pub(in super::super) fn restore_physical(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        prior: &OriginalDraftCheckpoint,
    ) -> Result<()> {
        if self.failed
            || !self.binding.matches(&binding.identity())
            || !prior.binding.matches(&self.binding)
            || !self.continues_from(&prior.origin)
        {
            return Err(Error::IdentityMismatch);
        }
        self.restore_ring(binding, dense, &prior.snapshot)
    }
    /// Roll the MTP ring back to `prior` and rebind it to the (already restored) target branch. The
    /// serve host calls this for a failed round after the target side was repaired: both physical
    /// restores are attempted by the caller's order (target first, then this).
    pub(in crate::qwen_forward) fn restore_current(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        prior: &OriginalDraftCheckpoint,
    ) -> Result<()> {
        self.restore_physical(binding, dense, prior)?;
        let actual = session.target_origin()?;
        self.rebind_restored(prior, &actual)
    }
    /// The empty checkpoint, the session and this draft do not all stand at position 0 of one session.
    fn reset_mismatch(
        &self,
        binding: &ModelBinding,
        empty: &OriginalDraftCheckpoint,
        actual: &TargetStepOrigin,
    ) -> bool {
        self.failed_by_device()
            || !self.binding.matches(&binding.identity())
            || !empty.binding.matches(&self.binding)
            || empty.origin.next_position() != 0
            || empty.snapshot.next_position() != 0
            || empty.first_materialized != 0
            || actual.next_position() != 0
            || !actual.same_session(&empty.origin)
            || !self.origin.same_session(actual)
    }
    /// The checkpoint does not name the session's position, or its snapshot does not cover it.
    fn resume_mismatch(
        &self,
        binding: &ModelBinding,
        point: &OriginalDraftCheckpoint,
        actual: &TargetStepOrigin,
    ) -> bool {
        self.failed
            || !self.binding.matches(&binding.identity())
            || !point.binding.matches(&self.binding)
            || !actual.same_session(&point.origin)
            || !self.origin.same_session(actual)
            || point.origin.next_position() != actual.next_position()
            || (!self.idle && (point.snapshot.next_position() as u64) < actual.next_position())
            || point.first_materialized > point.snapshot.next_position()
    }
    /// A new request starts from the empty prompt: roll the ring back to the empty snapshot taken at load
    /// (`empty`, position 0) and rebind it to the session, which must stand at position 0 again. Unlike
    /// `restore_current` the draft's current origin is NOT required to equal the checkpoint's: the whole
    /// previous request lies between them, and the empty ring holds no history to disagree with.
    pub(in crate::qwen_forward) fn reset_to_empty(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        empty: &OriginalDraftCheckpoint,
    ) -> Result<()> {
        let actual = session.target_origin()?;
        if self.reset_mismatch(binding, empty, &actual) {
            return Err(Error::IdentityMismatch);
        }
        self.restore_ring(binding, dense, &empty.snapshot)?;
        self.origin = actual;
        self.snapshot = empty.snapshot.clone();
        self.first_materialized = 0;
        // the empty ring holds no history: a refusal that touched nothing is healed by standing there again
        if self.refused {
            self.failed = false;
            self.refused = false;
        }
        Ok(())
    }
    /// Conversation resume (generate.cpp `mtp.kv_restore(resume)` after a checkpoint restore): roll the ring
    /// back to the snapshot `point` saved together with the target checkpoint the session was just restored to,
    /// and rebind it to the session. As in `reset_to_empty` the draft's current origin is not required to equal
    /// the checkpoint's (a later turn and a generation bump lie between them); the checkpoint must name the
    /// session's position and its snapshot must cover it. The snapshot is an immutable host image, so the
    /// restored ring holds exactly the cells it held when the checkpoint was taken.
    pub(in crate::qwen_forward) fn resume_at(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'ctx>,
        session: &QwenSession<'ctx>,
        point: &OriginalDraftCheckpoint,
    ) -> Result<()> {
        let actual = session.target_origin()?;
        if self.resume_mismatch(binding, point, &actual) {
            return Err(Error::IdentityMismatch);
        }
        self.restore_ring(binding, dense, &point.snapshot)?;
        self.origin = actual;
        self.snapshot = point.snapshot.clone();
        self.first_materialized = point.first_materialized;
        Ok(())
    }
    /// Whether the ring stands at the session's current origin (a request can continue from it as is).
    pub(in crate::qwen_forward) fn in_step(&self, binding: &ModelBinding, session: &QwenSession<'ctx>) -> bool {
        session.target_origin().is_ok_and(|origin| self.validate(binding, &origin).is_ok())
    }
    pub(in super::super) fn rebind_restored(
        &mut self,
        prior: &OriginalDraftCheckpoint,
        actual: &TargetStepOrigin,
    ) -> Result<()> {
        if self.failed
            || !self.continues_from(&prior.origin)
            || !actual.same_session(&prior.origin)
            || actual.next_position() != prior.origin.next_position()
            || (!self.idle && (prior.snapshot.next_position() as u64) < actual.next_position())
        {
            self.failed = true;
            return Err(Error::IdentityMismatch);
        }
        self.origin = actual.clone();
        self.snapshot = prior.snapshot.clone();
        self.first_materialized = prior.first_materialized;
        Ok(())
    }
    pub(in super::super) fn mark_failed(&mut self) {
        self.failed = true;
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.ring.take().map_or(Ok(()), |ring| ring.close().map_err(draft_driver_error))
    }
}
impl OriginalDraftPublication<'_, '_> {
    pub(in super::super) fn publish_validated(self, actual: TargetStepOrigin) {
        self.owner.origin = actual;
        self.owner.snapshot = self.snapshot;
        self.owner.first_materialized = self.first_materialized;
    }
}
impl Drop for OriginalDraftSession<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
