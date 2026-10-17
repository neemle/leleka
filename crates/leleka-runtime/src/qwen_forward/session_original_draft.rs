//! Canonical Original INT8 draft owner. Actual immutable driver snapshots are
//! bound to the real target branch; end metadata never invents older KV cells.
use super::*;
use leleka_cuda_driver::{Context,MtpOriginalInt8,MtpInt8Snapshot,CompletedDraftKv,CompletedOriginalMtpDraft};

pub(in crate::qwen_forward) struct OriginalDraftSession<'ctx>{
    binding:BindingIdentity,context:&'ctx Context<'ctx>,origin:TargetStepOrigin,
    ring:Option<MtpOriginalInt8<'ctx>>,snapshot:MtpInt8Snapshot,
    first_materialized:usize,failed:bool,
}
pub(in crate::qwen_forward) struct OriginalDraftCheckpoint{
    binding:BindingIdentity,origin:TargetStepOrigin,snapshot:MtpInt8Snapshot,first_materialized:usize,
}
impl OriginalDraftCheckpoint{
    /// Host bytes of the ring image (prefix-cache accounting; pages shared with neighbouring points are counted in full).
    pub(in crate::qwen_forward) fn host_bytes(&self)->usize{self.snapshot.encoded_bytes()}
}
/// Exclusive canonical loan is held until all target permits are prepared and
/// CUDA has completed. Publication below is only infallible assignment.
pub(super) struct OriginalDraftPublication<'a,'ctx>{
    owner:&'a mut OriginalDraftSession<'ctx>,snapshot:MtpInt8Snapshot,first_materialized:usize,
}
impl<'ctx> OriginalDraftSession<'ctx>{
    pub(in crate::qwen_forward) fn new(binding:&ModelBinding,session:&QwenSession<'ctx>,
        context:&'ctx Context<'ctx>)->Result<Self>{
        let origin=session.target_origin()?;
        if origin.next_position()!=0||!binding.identity().matches(&session.binding)
            ||!std::ptr::eq(context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        let ring=context.mtp_original_int8(8).map_err(draft_driver_error)?;
        let snapshot=ring.empty_snapshot().map_err(draft_driver_error)?;
        Ok(Self{binding:binding.identity(),context,origin,ring:Some(ring),snapshot,
            first_materialized:0,failed:false})
    }
    /// Literal MtpDrafter::init handoff.  The shared-layout constructor owns
    /// the physical INT8 state before it creates the scalar/full graph pair;
    /// this constructor preserves that owner instead of allocating a second
    /// independent ring for the same session.
    pub(in crate::qwen_forward) fn from_original_ring(binding:&ModelBinding,
        session:&QwenSession<'ctx>,context:&'ctx Context<'ctx>,ring:MtpOriginalInt8<'ctx>)
        ->Result<Self>{
        let origin=session.target_origin()?;
        if origin.next_position()!=0||!binding.identity().matches(&session.binding)
            ||!std::ptr::eq(context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        ring.validate_context(context).map_err(draft_driver_error)?;
        let snapshot=ring.empty_snapshot().map_err(draft_driver_error)?;
        Ok(Self{binding:binding.identity(),context,origin,ring:Some(ring),snapshot,
            first_materialized:0,failed:false})
    }
    fn validate(&self,binding:&ModelBinding,origin:&TargetStepOrigin)->Result<()> {
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if !self.binding.matches(&binding.identity())||!self.origin.same_prefix(origin)
            ||(self.snapshot.next_position() as u64)<origin.next_position()
            ||self.first_materialized>self.snapshot.next_position(){
            crate::bringup_trace!("DBG draft.validate mismatch: binding_ok={} same_prefix={} snapshot_next={} target_next={} draft_origin_next={} first_materialized={}",
                self.binding.matches(&binding.identity()), self.origin.same_prefix(origin), self.snapshot.next_position(),
                origin.next_position(), self.origin.next_position(), self.first_materialized);
            return Err(Error::IdentityMismatch);}
        let ring=self.ring.as_ref().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        ring.validate_snapshot(&self.snapshot).map_err(draft_driver_error)
    }
    pub(in crate::qwen_forward) fn checkpoint(&self,binding:&ModelBinding,session:&QwenSession<'ctx>)->Result<OriginalDraftCheckpoint>{
        let origin=session.target_origin()?;self.validate(binding,&origin)?;
        Ok(OriginalDraftCheckpoint{binding:self.binding.clone(),origin,snapshot:self.snapshot.clone(),
            first_materialized:self.first_materialized})
    }
    /// Only the authentic target transaction can lend this canonical snapshot
    /// and its actual device owner to the draft producer.
    pub(in crate::qwen_forward) fn with_pending_ring<R>(&mut self,binding:&ModelBinding,
        txn:&OriginalPromptTxn<'_, 'ctx>,execute:impl FnOnce(&mut MtpOriginalInt8<'ctx>,&MtpInt8Snapshot,usize)->Result<R>)->Result<R>{
        txn.check()?;self.validate(binding,&txn.phase.origin)?;
        let first_needed=usize::try_from(txn.end_position()).map_err(|_|Error::Overflow)?
            .saturating_sub(leleka_cuda_driver::MTP_ORIGINAL_WINDOW);
        let ring=self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        let result=execute(ring,&self.snapshot,first_needed);
        if ring.is_failed()||self.context.is_poisoned(){self.failed=true;}
        result
    }
    /// Verified serve rounds have no prompt transaction: their authoritative
    /// proof is the current target origin plus a completed verifier window.
    /// This lends the same canonical ring only while its physical snapshot
    /// exactly matches that target origin; an older or future draft cannot be
    /// presented as the current verification branch.
    pub(in crate::qwen_forward) fn with_current_ring<R>(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,execute:impl FnOnce(&mut MtpOriginalInt8<'ctx>,&MtpInt8Snapshot)->Result<R>)->Result<R>{
        let origin=session.target_origin()?;
        self.validate(binding,&origin)?;
        let ring=self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        let result=execute(ring,&self.snapshot);
        if ring.is_failed()||self.context.is_poisoned(){self.failed=true;}
        result
    }
    /// Literal generate.cpp ordering for a verified serve window: the target
    /// owner has already committed `a + 1` rows, while this independent MTP
    /// ring is still anchored at the pre-window snapshot.  A normal prompt
    /// loan cannot express that intentional position skew, so this transition
    /// requires both real origins explicitly.  It never advances target state.
    pub(in crate::qwen_forward) fn with_mtp_transition_ring<R>(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,before:&TargetStepOrigin,committed:&TargetStepOrigin,
        execute:impl FnOnce(&mut MtpOriginalInt8<'ctx>,&MtpInt8Snapshot)->Result<R>)->Result<R>{
        if self.failed||!self.binding.matches(&binding.identity())||!self.origin.same_prefix(before)
            ||!before.same_session(committed)||!std::ptr::eq(self.context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        // `before` belongs to the same surviving branch, whereas `committed`
        // is the only current target origin.  The prior position intentionally
        // differs after the verifier has published its accepted prefix.
        before.validate_projection_branch(session)?;
        committed.validate(session)?;
        if committed.next_position()<=before.next_position(){return Err(Error::IdentityMismatch);}
        let ring=self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        ring.validate_snapshot(&self.snapshot).map_err(draft_driver_error)?;
        let result=execute(ring,&self.snapshot);
        if ring.is_failed()||self.context.is_poisoned(){self.failed=true;}
        result
    }
    /// `with_mtp_transition_ring` for a draft LAUNCHED while the verifier's commit of `prospective` is enqueued and
    /// not yet published (generate.cpp enqueues the draft behind the commit): the session still stands exactly at
    /// `before`; `prospective` must be the same branch, further on. The completion is published only through
    /// `with_mtp_transition_ring` + `publish_mtp_completion` once the session holds `prospective`.
    pub(in crate::qwen_forward) fn with_mtp_launch_ring<R>(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,before:&TargetStepOrigin,prospective:&TargetStepOrigin,
        execute:impl FnOnce(&mut MtpOriginalInt8<'ctx>,&MtpInt8Snapshot)->Result<R>)->Result<R>{
        if self.failed||!self.binding.matches(&binding.identity())||!self.origin.same_prefix(before)
            ||!before.same_branch(prospective)||!std::ptr::eq(self.context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        before.validate(session)?;
        if prospective.next_position()<=before.next_position(){return Err(Error::IdentityMismatch);}
        let ring=self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        ring.validate_snapshot(&self.snapshot).map_err(draft_driver_error)?;
        let result=execute(ring,&self.snapshot);
        if ring.is_failed()||self.context.is_poisoned(){self.failed=true;}
        result
    }
    /// Rebinds only the independent MTP ring after its fully drained source
    /// draft.  The target state was committed by the verifier beforehand; this
    /// is deliberately incapable of minting or modifying a target origin.
    pub(in crate::qwen_forward) fn publish_mtp_completion(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,before:&TargetStepOrigin,committed:&TargetStepOrigin,
        completed:&CompletedOriginalMtpDraft<'ctx>)->Result<()>{
        // The preceding graph replaced `self.snapshot` with its completed
        // speculative snapshot, so this publication must validate that new
        // physical current state directly. Re-entering the pre-graph loan
        // would incorrectly demand the old snapshot after a successful draft.
        if self.failed||!self.binding.matches(&binding.identity())||!self.origin.same_prefix(before)
            ||!before.same_session(committed)||!std::ptr::eq(self.context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        before.validate_projection_branch(session)?;
        committed.validate(session)?;
        if committed.next_position()<=before.next_position(){return Err(Error::IdentityMismatch);}
        let ring=self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        completed.validate_current(ring).map_err(draft_driver_error)?;
        self.origin=committed.clone();
        self.snapshot=completed.final_snapshot().clone();
        self.first_materialized=self.first_materialized.min(self.snapshot.next_position());
        Ok(())
    }
    /// A completed MTP receipt is valid only for the exact committed target
    /// branch that produced it.  Its ring may extend beyond target position
    /// with provisional catch-up cells, which is why `with_current_ring` is
    /// intentionally not used here.
    pub(in crate::qwen_forward) fn with_mtp_current_ring<R>(&mut self,binding:&ModelBinding,
        session:&QwenSession<'ctx>,origin:&TargetStepOrigin,
        execute:impl FnOnce(&mut MtpOriginalInt8<'ctx>,&MtpInt8Snapshot)->Result<R>)->Result<R>{
        if self.failed||!self.binding.matches(&binding.identity())||!self.origin.same_prefix(origin)
            ||!std::ptr::eq(self.context,session.mtp_context()?){return Err(Error::IdentityMismatch);}
        origin.validate(session)?;
        let ring=self.ring.as_mut().ok_or(Error::IdentityMismatch)?;
        ring.validate_context(self.context).map_err(draft_driver_error)?;
        ring.validate_snapshot(&self.snapshot).map_err(draft_driver_error)?;
        let result=execute(ring,&self.snapshot);
        if ring.is_failed()||self.context.is_poisoned(){self.failed=true;}
        result
    }
    pub(super) fn prepare_publication<'a>(&'a mut self,binding:&ModelBinding,txn:&OriginalPromptTxn<'_, 'ctx>,
        completed:&CompletedDraftKv)->Result<OriginalDraftPublication<'a,'ctx>>{
        self.validate(binding,&txn.phase.origin)?;
        let ring=self.ring.as_ref().ok_or(Error::IdentityMismatch)?;
        completed.validate_current(ring).map_err(draft_driver_error)?;
        let end=usize::try_from(txn.end_position()).map_err(|_|Error::Overflow)?;
        let start=usize::try_from(txn.start_position()).map_err(|_|Error::Overflow)?;
        let first_materialized=published_first_materialized(self.first_materialized,self.snapshot.next_position(),
            start,completed.first_materialized(),end);
        if completed.next_position()!=end||end==0
            ||first_materialized>end.saturating_sub(leleka_cuda_driver::MTP_ORIGINAL_WINDOW)
            ||!completed.owner_id().same_owner(&self.snapshot.owner_id()){
            crate::bringup_trace!("DBG draft.prepare_publication refused: start={start} end={end} completed_next={} completed_first={} prior_first={} prior_next={} lower={first_materialized} same_owner={}",
                completed.next_position(),completed.first_materialized(),self.first_materialized,self.snapshot.next_position(),
                completed.owner_id().same_owner(&self.snapshot.owner_id()));
            return Err(Error::IdentityMismatch);
        }
        let snapshot=completed.snapshot_after(end-1).map_err(draft_driver_error)?;
        ring.validate_snapshot(&snapshot).map_err(draft_driver_error)?;
        Ok(OriginalDraftPublication{owner:self,snapshot,first_materialized})
    }
    /// All physical restores are attempted by the coupled target owner. An
    /// uncertain ring restore poisons this owner even when target rollback works.
    pub(super) fn restore_physical(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        prior:&OriginalDraftCheckpoint)->Result<()> {
        if self.failed||!self.binding.matches(&binding.identity())||!prior.binding.matches(&self.binding)
            ||!self.origin.same_prefix(&prior.origin){return Err(Error::IdentityMismatch);}
        let context=dense.retained_context(binding,self.context)?;
        let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
        let result=self.ring.as_mut().ok_or(Error::IdentityMismatch)?.restore(&mut workspace,&prior.snapshot)
            .map_err(draft_driver_error);
        if result.is_err(){self.failed=true;}
        result
    }
    /// Roll the MTP ring back to `prior` and rebind it to the (already restored) target branch. The
    /// serve host calls this for a failed round after the target side was repaired: both physical
    /// restores are attempted by the caller's order (target first, then this).
    pub(in crate::qwen_forward) fn restore_current(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&QwenSession<'ctx>,prior:&OriginalDraftCheckpoint)->Result<()> {
        self.restore_physical(binding,dense,prior)?;
        let actual=session.target_origin()?;
        self.rebind_restored(prior,&actual)
    }
    /// A new request starts from the empty prompt: roll the ring back to the empty snapshot taken at load
    /// (`empty`, position 0) and rebind it to the session, which must stand at position 0 again. Unlike
    /// `restore_current` the draft's current origin is NOT required to equal the checkpoint's: the whole
    /// previous request lies between them, and the empty ring holds no history to disagree with.
    pub(in crate::qwen_forward) fn reset_to_empty(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&QwenSession<'ctx>,empty:&OriginalDraftCheckpoint)->Result<()> {
        let actual=session.target_origin()?;
        if self.failed||!self.binding.matches(&binding.identity())||!empty.binding.matches(&self.binding)
            ||empty.origin.next_position()!=0||empty.snapshot.next_position()!=0||empty.first_materialized!=0
            ||actual.next_position()!=0||!actual.same_session(&empty.origin)||!self.origin.same_session(&actual){
            return Err(Error::IdentityMismatch);
        }
        let context=dense.retained_context(binding,self.context)?;
        let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
        let result=self.ring.as_mut().ok_or(Error::IdentityMismatch)?.restore(&mut workspace,&empty.snapshot)
            .map_err(draft_driver_error);
        if result.is_err(){self.failed=true;return result;}
        self.origin=actual;self.snapshot=empty.snapshot.clone();self.first_materialized=0;Ok(())
    }
    /// Conversation resume (generate.cpp `mtp.kv_restore(resume)` after a checkpoint restore): roll the ring
    /// back to the snapshot `point` saved together with the target checkpoint the session was just restored to,
    /// and rebind it to the session. As in `reset_to_empty` the draft's current origin is not required to equal
    /// the checkpoint's (a later turn and a generation bump lie between them); the checkpoint must name the
    /// session's position and its snapshot must cover it. The snapshot is an immutable host image, so the
    /// restored ring holds exactly the cells it held when the checkpoint was taken.
    pub(in crate::qwen_forward) fn resume_at(&mut self,binding:&ModelBinding,dense:&DenseWeightCache<'ctx>,
        session:&QwenSession<'ctx>,point:&OriginalDraftCheckpoint)->Result<()> {
        let actual=session.target_origin()?;
        if self.failed||!self.binding.matches(&binding.identity())||!point.binding.matches(&self.binding)
            ||!actual.same_session(&point.origin)||!self.origin.same_session(&actual)
            ||point.origin.next_position()!=actual.next_position()
            ||(point.snapshot.next_position() as u64)<actual.next_position()
            ||point.first_materialized>point.snapshot.next_position(){
            return Err(Error::IdentityMismatch);
        }
        let context=dense.retained_context(binding,self.context)?;
        let mut workspace=dense.native_batch_workspace(binding,context)?.ok_or(Error::IdentityMismatch)?;
        let result=self.ring.as_mut().ok_or(Error::IdentityMismatch)?.restore(&mut workspace,&point.snapshot)
            .map_err(draft_driver_error);
        if result.is_err(){self.failed=true;return result;}
        self.origin=actual;self.snapshot=point.snapshot.clone();self.first_materialized=point.first_materialized;Ok(())
    }
    /// Whether the ring stands at the session's current origin (a request can continue from it as is).
    pub(in crate::qwen_forward) fn in_step(&self,binding:&ModelBinding,session:&QwenSession<'ctx>)->bool{
        session.target_origin().is_ok_and(|origin|self.validate(binding,&origin).is_ok())
    }
    pub(super) fn rebind_restored(&mut self,prior:&OriginalDraftCheckpoint,actual:&TargetStepOrigin)->Result<()> {
        if self.failed||!self.origin.same_prefix(&prior.origin)||!actual.same_session(&prior.origin)
            ||actual.next_position()!=prior.origin.next_position()
            ||(prior.snapshot.next_position() as u64)<actual.next_position(){self.failed=true;return Err(Error::IdentityMismatch);}
        self.origin=actual.clone();self.snapshot=prior.snapshot.clone();self.first_materialized=prior.first_materialized;Ok(())
    }
    pub(super) fn mark_failed(&mut self){self.failed=true;}
    pub(in crate::qwen_forward) fn close(mut self)->Result<()>{self.close_inner()}
    fn close_inner(&mut self)->Result<()>{self.failed=true;self.ring.take().map_or(Ok(()),|ring|ring.close().map_err(draft_driver_error))}
}
impl OriginalDraftPublication<'_, '_>{
    pub(super) fn publish_validated(self,actual:TargetStepOrigin){
        self.owner.origin=actual;self.owner.snapshot=self.snapshot;self.owner.first_materialized=self.first_materialized;
    }
}
impl Drop for OriginalDraftSession<'_>{fn drop(&mut self){let _=self.close_inner();}}
/// The ring's lower materialized bound after a prompt chunk `[start, end)` whose recording materialized
/// `[chunk_first, end)`. The driver reports the chunk's own bound (`cell0 + r0`); when the chunk starts where
/// the ring's materialized range already reaches (`prior_next >= start`) and recorded from its first row, the
/// range simply continues and keeps the earlier bound. A chunk that skipped its leading rows (the Original's
/// `first_needed` cut) starts a new range at its own bound. Taking the chunk's bound alone made every chunk
/// after the first look as if `[0, start)` had never been recorded, so the second chunk of every multi-chunk
/// prompt was refused (`first_materialized > end - MTP_ORIGINAL_WINDOW`).
fn published_first_materialized(prior_first:usize,prior_next:usize,start:usize,chunk_first:usize,end:usize)->usize{
    if chunk_first==start&&prior_next>=start&&prior_first<=start&&start<end {prior_first} else {chunk_first}
}
#[cfg(test)]
mod first_materialized_tests{
    use super::published_first_materialized as lower;
    use leleka_cuda_driver::MTP_ORIGINAL_WINDOW as W;
    /// Walk a whole prompt in chunks the way `prefill_actions` does and check every publication's bound.
    fn walk(prompt:usize,chunk:usize)->Vec<(usize,usize)>{
        let (mut first,mut next)=(0usize,0usize);let mut out=Vec::new();
        let mut start=0;
        while start<prompt-1 {let end=(start+chunk).min(prompt-1);
            // with_pending_ring: first_needed = end - window; the driver records from max(first_needed, start)
            let chunk_first=end.saturating_sub(W).max(start);
            first=lower(first,next,start,chunk_first,end);next=end;out.push((first,end));start=end;}
        out
    }
    #[test]
    fn contiguous_chunks_keep_the_rings_lower_bound(){
        // the 8000-token prompt of job 311: four 2048-row chunks
        for (first,end) in walk(8000,2048) {assert_eq!(first,0);assert!(first<=end.saturating_sub(W));}
        // the 40000-token prompt of job 310: twenty chunks, past the 32768-cell window
        for (first,end) in walk(40000,2048) {assert!(first<=end.saturating_sub(W),"{first} {end}");}
        assert_eq!(lower(0,2048,2048,2048,4096),0);
    }
    #[test]
    fn a_chunk_that_skipped_rows_or_left_a_gap_starts_a_new_range(){
        assert_eq!(lower(0,2048,2048,2100,4096),2100);   // leading rows skipped
        assert_eq!(lower(0,1024,2048,2048,4096),2048);   // the ring did not reach the chunk's start
        assert_eq!(lower(0,0,0,0,2048),0);               // first chunk
    }
    #[test]
    fn the_old_rule_refused_the_second_chunk(){
        // what publication checked before: the chunk's own bound against the window
        let (start,end)=(2048usize,4096usize);
        assert!(start>end.saturating_sub(W));
        assert!(lower(0,start,start,start,end)<=end.saturating_sub(W));
    }
}
fn draft_driver_error(error:leleka_cuda_driver::Error)->Error{match error{
    leleka_cuda_driver::Error::ContextMismatch=>Error::IdentityMismatch,
    leleka_cuda_driver::Error::InvalidQwenShape|leleka_cuda_driver::Error::InvalidSize=>Error::InvalidDimension,
    leleka_cuda_driver::Error::BudgetExceeded|leleka_cuda_driver::Error::HostAllocation=>Error::InputAllocation,
    leleka_cuda_driver::Error::NonFiniteMmqOutput(_)=>Error::NonFinite,
    leleka_cuda_driver::Error::UnsupportedQwenOperation=>Error::Unsupported(Stage::Session),
    _=>Error::CudaExecution,
}}
