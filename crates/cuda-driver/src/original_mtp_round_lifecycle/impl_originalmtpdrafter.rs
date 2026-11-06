//! Moved out of the parent module by STRA-338: impl OriginalMtpDrafter.

#[allow(unused_imports)]
use super::*;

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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_public_prefill<'source, 'arena, 'loan>(
        &self,
        residual: Option<&'source OriginalDeviceResidual<'arena, 'loan, 'ctx>>,
        ring: &MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &'source [i32],
        cell0: usize,
        settings: &DraftSettings,
        sync: OriginalMtpPrefillSync,
    ) -> Result<OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx>> {
        self.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        ring.validate_snapshot(prior)?;
        if ring.max_t != self.max_t {
            return Err(Error::InvalidQwenShape);
        }
        if cell0.checked_add(tokens.len()).is_none_or(|e| e > MTP_ORIGINAL_MAX_CELLS) {
            return Err(Error::InvalidProjectionShape);
        }
        match residual {
            Some(r) if r.context_matches(self.context) && r.rows() == tokens.len() => {}
            None if tokens.is_empty() => {}
            Some(r) if !r.context_matches(self.context) => return Err(Error::ContextMismatch),
            _ => return Err(Error::InvalidProjectionShape),
        }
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
            sync,
        };
        if sync == OriginalMtpPrefillSync::Once && !tokens.is_empty() {
            let n = tokens.len();
            let bytes = n.checked_mul(PUBLIC_RECORD_WORDS * 4).ok_or(Error::InvalidSize)?;
            plan.records.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
            plan.records.resize(bytes, 0);
            for (i, token) in tokens.iter().enumerate() {
                plan.records[i * 4..i * 4 + 4].copy_from_slice(&token.to_ne_bytes());
                let step = public_step(cell0 + i)?;
                for (j, value) in step.into_iter().enumerate() {
                    let offset = (n + i * 4 + j) * 4;
                    plan.records[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
                }
                for h in 0..PUBLIC_HEADS {
                    let offset = (5 * n + i * PUBLIC_HEADS + h) * 4;
                    plan.records[offset..offset + 4].copy_from_slice(&step[0].to_ne_bytes());
                }
            }
        }
        Ok(plan)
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
        self.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if ring.max_t != self.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let Some(plan) = OriginalMtpResumePlan::from_ring(ring, upto)? else {
            return Ok(());
        };
        ring.validate_snapshot(prior)?;
        if prior.0.end < upto as usize || ring.current.as_ref().is_none_or(|current| !Rc::ptr_eq(&current.0, &prior.0))
        {
            return Err(Error::InvalidQwenShape);
        }
        let physical = ring.retain_physical_resources()?;
        let module = Rc::clone(
            self.full.as_ref().ok_or(Error::ContextPoisoned)?.inner.modules.first().ok_or(Error::ContextPoisoned)?,
        );
        // At most two wrapping runs * four actual INT8 runs. ALL bounds and
        // source/whole-owner loans are established before the first command.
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
        let previous = ring.current.take();
        let stream = self.stream.as_mut().ok_or(Error::ContextPoisoned)?;
        let copied = stream.with_enqueue(|handle| {
            for (dst, src, bytes) in copies.iter().take(count).copied() {
                module.copy(dst, src, bytes, handle)?;
            }
            Ok(())
        });
        // Always attempt the real stream drain after entering the operation,
        // preserve the first copy error, retain actual sources on uncertainty.
        let drained = stream.synchronize();
        if copied.is_err() || drained.is_err() {
            self.failed = true;
            ring.failed = true;
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(physical);
            std::mem::forget(module);
            return combine(copied, drained);
        }
        ring.current = previous;
        physical.validate_context(self.context)?;
        Ok(())
    }

    /// Public-array adapter over the genuine existing graph executor. It NEVER
    /// reads token/probability output before actual graph drain, and retains the
    /// completed ring/window product in its return value for subsequent replay.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_public(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        accepted_row: usize,
        settings: &DraftSettings,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        drafts: &mut [i32],
        probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.validate_public_output_extent(drafts, probabilities.as_deref())?;
        let completion = self.draft_from_verifier(
            ring,
            prior,
            window,
            selection,
            accepted_row,
            settings.max_drafts(),
            min_probability,
            policy,
            coupled,
        )?;
        completion.validate_current(ring)?;
        self.copy_public_draft_output(&completion, drafts, probabilities)?;
        Ok(completion)
    }

    /// Existing direct first-round executor makes T real synchronous D2D copies
    /// of the authentic single-row verifier R, then stages T copies of its real
    /// matching head token. Caller shape errors are refused BEFORE those copies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_first_public(
        &mut self,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>,
        selection: NativeHeadSelection,
        rows: usize,
        settings: &DraftSettings,
        min_probability: f32,
        policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        drafts: &mut [i32],
        probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.validate_public_output_extent(drafts, probabilities.as_deref())?;
        if rows == 0 || rows > self.max_t {
            return Err(Error::InvalidQwenShape);
        }
        let completion = self.draft_first_from_verifier(
            ring,
            prior,
            window,
            selection,
            rows,
            settings.max_drafts(),
            min_probability,
            policy,
            coupled,
        )?;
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
