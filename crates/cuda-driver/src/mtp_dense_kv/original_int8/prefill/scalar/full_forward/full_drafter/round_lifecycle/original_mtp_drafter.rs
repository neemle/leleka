//! Public (crate-level) lifecycle of a loaded OriginalMtpDrafter: idle, public prefill planning, KV resume copies
//! from the host pools, and the array-based draft_public / draft_first_public adapters over the graph executor.

use super::{
    CompletedOriginalMtpDraft, DraftSettings, Error, FM, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW,
    MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalRingResources, OriginalDeviceResidual, OriginalMtpDrafter,
    OriginalMtpPrefillPlan, OriginalMtpPrefillRequest, OriginalMtpPrefillSync, OriginalMtpResumePlan, PAGE_BYTES,
    PUBLIC_HEADS, PUBLIC_RECORD_WORDS, Rc, Result, combine, public_step,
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

    /// Concrete genuine-source preparation for the literal public prefill host
    /// loop. This returns NO successful-KV product and enqueues no CUDA work.
    pub(crate) fn plan_public_prefill<'source, 'arena, 'loan>(
        &self,
        request: OriginalMtpPrefillRequest<'source, 'arena, 'loan, 'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        settings: &DraftSettings,
    ) -> Result<OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx>> {
        let OriginalMtpPrefillRequest { residual, tokens, cell0, sync } = request;
        self.check_prefill_inputs(request, ring, prior)?;
        // Loaded existing owner is the literal fixed-window branch. A future
        // custom-window SessionState must expose its own authenticated geometry,
        // not pass a guessed cutoff to this method.
        let first_needed = settings.first_needed(MTP_ORIGINAL_WINDOW as i64).map_err(|_| Error::InvalidSize)?;
        let mut plan = OriginalMtpPrefillPlan {
            residual,
            tokens,
            records: Vec::new(),
            cell0,
            first_needed,
            max_t: self.max_t,
            row_bytes: self.context.serving().draft_shape().hc_width() * 4,
            sync,
        };
        if sync == OriginalMtpPrefillSync::Once && !tokens.is_empty() {
            fill_public_records(&mut plan.records, tokens, cell0)?;
        }
        Ok(plan)
    }
    fn check_prefill_inputs(
        &self,
        request: OriginalMtpPrefillRequest<'_, '_, '_, 'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
    ) -> Result<()> {
        let OriginalMtpPrefillRequest { residual, tokens, cell0, .. } = request;
        self.check_prefill_ring(ring, prior)?;
        if cell0.checked_add(tokens.len()).is_none_or(|e| e > MTP_ORIGINAL_MAX_CELLS) {
            return Err(Error::InvalidProjectionShape);
        }
        self.check_prefill_residual(residual, tokens.len())
    }
    fn check_prefill_ring(&self, ring: &MtpOriginalInt8<'ctx>, prior: &MtpInt8Snapshot) -> Result<()> {
        self.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        ring.validate_snapshot(prior)?;
        if ring.max_t != self.max_t {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    fn check_prefill_residual(
        &self,
        residual: Option<&OriginalDeviceResidual<'_, '_, 'ctx>>,
        token_count: usize,
    ) -> Result<()> {
        match residual {
            Some(r) if r.context_matches(self.context) && r.rows() == token_count => {}
            None if token_count == 0 => {}
            Some(r) if !r.context_matches(self.context) => return Err(Error::ContextMismatch),
            _ => return Err(Error::InvalidProjectionShape),
        }
        Ok(())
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

/// At most two wrapping runs * four actual INT8 runs. ALL bounds and
/// source/whole-owner loans are established before the first command.
fn resume_copies(ring: &MtpOriginalInt8<'_>, plan: &OriginalMtpResumePlan) -> Result<([(u64, u64, usize); 8], usize)> {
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

/// The public prefill records (token, step words and head words per row) of a once-synchronised plan.
fn fill_public_records(records: &mut Vec<u8>, tokens: &[i32], cell0: usize) -> Result<()> {
    let n = tokens.len();
    let bytes = n.checked_mul(PUBLIC_RECORD_WORDS * 4).ok_or(Error::InvalidSize)?;
    records.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    records.resize(bytes, 0);
    for (i, token) in tokens.iter().enumerate() {
        records[i * 4..i * 4 + 4].copy_from_slice(&token.to_ne_bytes());
        let step = public_step(cell0 + i)?;
        for (j, value) in step.into_iter().enumerate() {
            let offset = (n + i * 4 + j) * 4;
            records[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        for h in 0..PUBLIC_HEADS {
            let offset = (5 * n + i * PUBLIC_HEADS + h) * 4;
            records[offset..offset + 4].copy_from_slice(&step[0].to_ne_bytes());
        }
    }
    Ok(())
}
