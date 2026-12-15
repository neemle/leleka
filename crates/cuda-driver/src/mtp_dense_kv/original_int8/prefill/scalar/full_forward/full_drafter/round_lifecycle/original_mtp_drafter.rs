//! Public (crate-level) lifecycle of a loaded OriginalMtpDrafter: idle, public prefill planning, KV resume copies
//! from the host pools, and the array-based draft_public / draft_first_public adapters over the graph executor.

use super::{
    CompletedOriginalMtpDraft, Error, FM, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MtpInt8Snapshot, MtpOriginalInt8,
    MtpOriginalRingResources, OriginalMtpDrafter, OriginalMtpResumePlan, PAGE_BYTES, Rc, Result, combine,
};
use crate::{AcceptedWindow, DraftOutput, DraftSampling, DraftTarget, RepeatRowWindow};

impl<'ctx> OriginalMtpDrafter<'ctx> {
    pub(crate) fn loaded_max_t(&self) -> Result<usize> {
        self.validate_context(self.context)?;
        Ok(self.max_t)
    }
    /// Whether the retained layout carries the coupled-sampler resources
    /// (`setup_coupled` succeeded to allocation), as built by the loader.
    pub(crate) fn loaded_coupled(&self) -> Result<bool> {
        self.validate_context(self.context)?;
        Ok(self.full.as_ref().ok_or(Error::ContextPoisoned)?.inner.coupled)
    }
    /// Original header idle: no other stream, event or device-wide wait replaces
    /// cs_. Closed loaded owner always has that real stream; an unloaded actor
    /// remains the separate original_mtp_actor module.
    pub(crate) fn idle_public(&mut self) -> Result<()> {
        self.validate_context(self.context)?;
        let result = self.stream.as_ref().ok_or(Error::ContextPoisoned)?.synchronize();
        if result.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        result
    }

    /// Literal kv_restore wrapping-run copies from actual mapped host pools to
    /// actual resident slots, on cs_. No full snapshot rematerialization, table
    /// reset, generation remint or NativeBatchWorkspace stream substitutes here.
    /// The caller supplies the genuine current canonical prior, whose pages
    /// authenticate the host coverage the continuation is allowed to restore.
    pub(crate) fn resume_public_kv(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        upto: i64,
    ) -> Result<()> {
        let Some(plan) = self.check_resume(ring, prior, upto)? else {
            return Ok(());
        };
        let physical = ring.retain_physical_resources()?;
        let module = Rc::clone(
            self.full.as_ref().ok_or(Error::ContextPoisoned)?.inner.modules.first().ok_or(Error::ContextPoisoned)?,
        );
        let (copies, count) = resume_copies(ring, &plan)?;
        self.drain_resume(ring, physical, module, &copies[..count])
    }
    fn check_resume(
        &self,
        ring: &MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        upto: i64,
    ) -> Result<Option<OriginalMtpResumePlan>> {
        self.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if ring.max_t != self.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let Some(plan) = OriginalMtpResumePlan::from_ring(ring, upto)? else {
            return Ok(None);
        };
        ring.validate_snapshot(prior)?;
        if prior.0.end < upto as usize || ring.current.as_ref().is_none_or(|current| !Rc::ptr_eq(&current.0, &prior.0))
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(Some(plan))
    }
    fn drain_resume(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        physical: MtpOriginalRingResources<'ctx>,
        module: Rc<FM>,
        copies: &[(u64, u64, usize)],
    ) -> Result<()> {
        let previous = ring.current.take();
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let copied = stream.with_enqueue(|handle| {
            for (dst, src, bytes) in copies.iter().copied() {
                module.copy(dst, src, bytes, handle)?;
            }
            Ok(())
        });
        // Always attempt the real stream drain after entering the operation,
        // preserve the first copy error, retain actual sources on uncertainty.
        let drained = stream.synchronize();
        if copied.is_err() || drained.is_err() {
            self.abandon_resume(ring, physical, module);
            return combine(copied, drained);
        }
        ring.current = previous;
        physical.validate_context(self.context)?;
        Ok(())
    }
    /// Uncertain completion: poison, and retain the actual sources instead of releasing them.
    fn abandon_resume(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        physical: MtpOriginalRingResources<'ctx>,
        module: Rc<FM>,
    ) {
        self.failed = true;
        ring.failed = true;
        self.context.poison();
        self.context.retain_driver();
        std::mem::forget(physical);
        std::mem::forget(module);
    }

    /// Public-array adapter over the genuine existing graph executor. It NEVER
    /// reads token/probability output before actual graph drain, and retains the
    /// completed ring/window product in its return value for subsequent replay.
    pub(crate) fn draft_public(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: AcceptedWindow<'ctx>,
        sampling: DraftSampling<'_>,
        output: DraftOutput<'_>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let DraftOutput { drafts, probabilities } = output;
        self.validate_public_output_extent(drafts, probabilities.as_deref())?;
        let DraftTarget { ring, prior, policy } = target;
        let completion = self.draft_from_verifier(DraftTarget { ring: &mut *ring, prior, policy }, window, sampling)?;
        self.complete_public(completion, ring, drafts, probabilities)
    }

    /// Existing direct first-round executor makes T real synchronous D2D copies
    /// of the authentic single-row verifier R, then stages T copies of its real
    /// matching head token. Caller shape errors are refused BEFORE those copies.
    pub(crate) fn draft_first_public(
        &mut self,
        target: DraftTarget<'_, 'ctx>,
        window: RepeatRowWindow<'ctx>,
        sampling: DraftSampling<'_>,
        output: DraftOutput<'_>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        let DraftOutput { drafts, probabilities } = output;
        self.validate_first_public(drafts, probabilities.as_deref(), window.rows)?;
        let DraftTarget { ring, prior, policy } = target;
        let completion =
            self.draft_first_from_verifier(DraftTarget { ring: &mut *ring, prior, policy }, window, sampling)?;
        self.complete_public(completion, ring, drafts, probabilities)
    }
    fn validate_first_public(&self, drafts: &[i32], probabilities: Option<&[f32]>, rows: usize) -> Result<()> {
        self.validate_public_output_extent(drafts, probabilities)?;
        if rows == 0 || rows > self.max_t {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn complete_public(
        &self,
        completion: CompletedOriginalMtpDraft<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        drafts: &mut [i32],
        probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        completion.validate_current(ring)?;
        self.copy_public_draft_output(&completion, drafts, probabilities)?;
        Ok(completion)
    }
    pub(super) fn validate_public_output_extent(&self, drafts: &[i32], probabilities: Option<&[f32]>) -> Result<()> {
        self.validate_context(self.context)?;
        // draft0 runs even for max_t==1 and max_drafts<=0. Original array API
        // expects callers to provide this physical word, despite its T-1 prose.
        let extent = self.max_t.saturating_sub(1).max(1);
        if drafts.len() < extent || probabilities.is_some_and(|p| p.len() < extent) {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
}

impl OriginalMtpResumePlan {
    pub(super) fn from_ring(ring: &MtpOriginalInt8<'_>, upto: i64) -> Result<Option<Self>> {
        ring.validate()?;
        // Existing selected owner represents Original mode2 unless its genuine
        // fully-resident fallback succeeded. Optional alternate modes are not
        // accepted by this type and are not guessed from a caller integer.
        if upto <= 0 || ring.fully_resident()? {
            return Ok(None);
        }
        let upto = usize::try_from(upto).map_err(|_| Error::InvalidSize)?;
        if upto > MTP_ORIGINAL_MAX_CELLS || ring.slots == 0 {
            return Err(Error::InvalidQwenShape);
        }
        let end = upto.div_ceil(4);
        Ok(Some(Self { begin: end.saturating_sub(ring.slots), end, slots: ring.slots }))
    }
}

/// One resume copy: the device address, the host address and the byte count.
type ResumeCopy = (u64, u64, usize);

/// At most two wrapping runs * four actual INT8 runs. ALL bounds and
/// source/whole-owner loans are established before the first command.
fn resume_copies(ring: &MtpOriginalInt8<'_>, plan: &OriginalMtpResumePlan) -> Result<([ResumeCopy; 8], usize)> {
    let mut copies = [(0u64, 0u64, 0usize); 8];
    let mut count = 0;
    let mut block = plan.begin;
    while block < plan.end {
        let slot = block % plan.slots;
        let run = (plan.end - block).min(plan.slots - slot);
        for (i, page_bytes) in PAGE_BYTES.into_iter().enumerate() {
            let bytes = run.checked_mul(page_bytes).ok_or(Error::InvalidSize)?;
            copies[count] = (
                ring.sub(i, slot * page_bytes, bytes)?,
                ring.mapped()?.address(HOST_OFFSETS[i] + block * page_bytes, bytes)?,
                bytes,
            );
            count += 1;
        }
        block += run;
    }
    Ok((copies, count))
}
