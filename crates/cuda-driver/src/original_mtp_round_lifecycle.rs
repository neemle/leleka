//! Remaining public MtpDrafter lifecycle from core/mtp.cpp608..850.
//!
//! Register ONLY as a private child of mtp_original_full_drafter. That placement
//! permits access to the real drafter/scalar/ring ancestors, without exposing
//! their physical addresses or inventing a loaded actor. Numerical graph bodies,
//! loader, settings, sampler and SessionState are existing owners.
//!
//! PrefillPlan below is scheduling/records data, NEVER a KV completion. Existing
//! scalar::record is separately callable, but has documented transport gaps: it
//! returns early for all-skipped groups, preallocates records to prompt_cap, and
//! restores/materializes canonical snapshots. This file does not relabel those
//! differences as literal public prefill parity.
use super::*;
use crate::original_mtp_actor::DraftSettings;

const PUBLIC_HEADS: usize = 24;
const PUBLIC_RESIDUAL_BYTES: usize = 4 * 2560 * 4;
const PUBLIC_RECORD_WORDS: usize = 1 + 4 + PUBLIC_HEADS;

/// The Original static environment-presence decision is supplied explicitly by
/// the model's startup parser. No environment lookup or mode inference here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OriginalMtpPrefillSync { Once, PerGroup }

/// These operations grant no readiness or source authority. The binding must
/// use this plan's retained real residual and existing scalar capture resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OriginalMtpPrefillAction {
    EnsureDeviceRecords { words: usize },
    UploadAllRecords,
    SkippedGroup { row: usize, rows: usize },
    Capture { rows: usize, device_inputs: bool },
    WriteMappedRecords { row: usize, rows: usize },
    CopyTokens { source_word: usize, words: usize },
    CopySteps { source_word: usize, words: usize },
    CopyPositions { source_word: usize, words: usize },
    CopyResidual { source_byte: usize, bytes: usize },
    Launch { rows: usize, device_inputs: bool },
    Synchronize,
}

/// Affine input borrow retained through the complete host schedule. No arbitrary
/// DeviceBuffer or host F32 slice can be substituted for the actual prompt R.
pub(crate) struct OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx> {
    residual: Option<&'source OriginalDeviceResidual<'arena, 'loan, 'ctx>>,
    tokens: &'source [i32],
    records: Vec<u8>,
    cell0: usize,
    first_needed: i64,
    max_t: usize,
    sync: OriginalMtpPrefillSync,
}

impl<'source, 'arena, 'loan, 'ctx> OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx> {
    pub(crate) fn residual(&self) -> Option<&OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.residual
    }
    pub(crate) fn tokens(&self) -> &[i32] { self.tokens }
    /// Bulk path uploads every row, including rows in skipped groups. Mapped
    /// path has no whole-prompt records allocation, matching the Original branch.
    pub(crate) fn bulk_records(&self) -> &[u8] { &self.records }
    pub(crate) fn metadata_bytes(&self) -> Result<usize> {
        std::mem::size_of::<Self>().checked_add(self.records.capacity())
            .ok_or(Error::BudgetExceeded)
    }
    pub(crate) fn first_needed(&self) -> i64 { self.first_needed }
    pub(crate) fn actions(&self) -> OriginalMtpPrefillActions<'_, 'source, 'arena, 'loan, 'ctx> {
        OriginalMtpPrefillActions { plan: self, row: 0, stage: 0, initial: 0, final_sync: false }
    }
    /// Exactly the four step words and all per-head positions for an actual row.
    /// The mapped writer uses this only AFTER that group's capture succeeds.
    pub(crate) fn mapped_row(&self, row: usize) -> Result<(i32, [i32; 4], [i32; PUBLIC_HEADS])> {
        let token = *self.tokens.get(row).ok_or(Error::InvalidSize)?;
        let cell = self.cell0.checked_add(row).ok_or(Error::InvalidSize)?;
        let step = public_step(cell)?;
        Ok((token, step, [step[0]; PUBLIC_HEADS]))
    }
}

fn public_step(cell: usize) -> Result<[i32; 4]> {
    let end = cell.checked_add(1).ok_or(Error::InvalidSize)?;
    if end > MTP_ORIGINAL_MAX_CELLS { return Err(Error::InvalidQwenShape); }
    Ok([cell as i32, end as i32, (end / 4) as i32, end as i32])
}

pub(crate) struct OriginalMtpPrefillActions<'plan, 'source, 'arena, 'loan, 'ctx> {
    plan: &'plan OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx>,
    row: usize,
    stage: u8,
    initial: u8,
    final_sync: bool,
}
impl Iterator for OriginalMtpPrefillActions<'_, '_, '_, '_, '_> {
    type Item = OriginalMtpPrefillAction;
    fn next(&mut self) -> Option<Self::Item> {
        use OriginalMtpPrefillAction as A;
        let p = self.plan;
        let n = p.tokens.len();
        let bulk = p.sync == OriginalMtpPrefillSync::Once && n > 0;
        if bulk && self.initial < 2 {
            let action = if self.initial == 0 { A::EnsureDeviceRecords { words: n * PUBLIC_RECORD_WORDS } }
                else { A::UploadAllRecords };
            self.initial += 1;
            return Some(action);
        }
        while self.row < n {
            let row = self.row;
            let t = p.max_t.min(n - row);
            if self.stage == 0 && (p.cell0 + row + t) as i64 <= p.first_needed {
                self.row += t;
                return Some(A::SkippedGroup { row, rows: t });
            }
            let action = if bulk {
                match self.stage {
                    0 => A::Capture { rows: t, device_inputs: true },
                    1 => A::CopyTokens { source_word: row, words: t },
                    2 => A::CopySteps { source_word: n + 4 * row, words: 4 * t },
                    3 => A::CopyPositions { source_word: 5 * n + PUBLIC_HEADS * row, words: PUBLIC_HEADS * t },
                    4 => A::CopyResidual { source_byte: row * PUBLIC_RESIDUAL_BYTES, bytes: t * PUBLIC_RESIDUAL_BYTES },
                    _ => A::Launch { rows: t, device_inputs: true },
                }
            } else {
                match self.stage {
                    0 => A::Capture { rows: t, device_inputs: false },
                    1 => A::WriteMappedRecords { row, rows: t },
                    2 => A::CopyResidual { source_byte: row * PUBLIC_RESIDUAL_BYTES, bytes: t * PUBLIC_RESIDUAL_BYTES },
                    3 => A::Launch { rows: t, device_inputs: false },
                    _ => A::Synchronize,
                }
            };
            self.stage += 1;
            if self.stage == if bulk { 6 } else { 5 } { self.stage = 0; self.row += t; }
            return Some(action);
        }
        // Bulk n>0 synchronizes once even when EVERY group was skipped. n==0
        // follows the old mapped branch and performs no synchronization.
        if bulk && !self.final_sync { self.final_sync = true; return Some(A::Synchronize); }
        None
    }
}

/// Range and wrapping copies are derived only from the admitted actual ring.
/// PRIVATE fields deliberately prevent externally manufactured resume plans.
struct OriginalMtpResumePlan { begin: usize, end: usize, slots: usize }
impl OriginalMtpResumePlan {
    fn from_ring(ring: &MtpOriginalInt8<'_>, upto: i64) -> Result<Option<Self>> {
        ring.validate()?;
        // Existing selected owner represents Original mode2 unless its genuine
        // fully-resident fallback succeeded. Optional alternate modes are not
        // accepted by this type and are not guessed from a caller integer.
        if upto <= 0 || ring.fully_resident()? { return Ok(None); }
        let upto = usize::try_from(upto).map_err(|_|Error::InvalidSize)?;
        if upto > MTP_ORIGINAL_MAX_CELLS || ring.slots == 0 { return Err(Error::InvalidQwenShape); }
        let end = upto.div_ceil(4);
        Ok(Some(Self { begin: end.saturating_sub(ring.slots), end, slots: ring.slots }))
    }
}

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
        if result.is_err() { self.failed = true; self.context.poison(); self.context.retain_driver(); }
        result
    }

    /// Concrete genuine-source preparation for the literal public prefill host
    /// loop. This returns NO successful-KV product and enqueues no CUDA work.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_public_prefill<'source, 'arena, 'loan>(
        &self, residual: Option<&'source OriginalDeviceResidual<'arena, 'loan, 'ctx>>,
        ring: &MtpOriginalInt8<'ctx>, prior: &MtpInt8Snapshot,
        tokens: &'source [i32], cell0: usize, settings: &DraftSettings,
        sync: OriginalMtpPrefillSync,
    ) -> Result<OriginalMtpPrefillPlan<'source, 'arena, 'loan, 'ctx>> {
        self.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        ring.validate_snapshot(prior)?;
        if ring.max_t != self.max_t { return Err(Error::InvalidQwenShape); }
        if cell0.checked_add(tokens.len()).is_none_or(|e|e>MTP_ORIGINAL_MAX_CELLS) {
            return Err(Error::InvalidProjectionShape);
        }
        match residual {
            Some(r) if r.context_matches(self.context) && r.rows() == tokens.len() => {},
            None if tokens.is_empty() => {},
            Some(r) if !r.context_matches(self.context) => return Err(Error::ContextMismatch),
            _ => return Err(Error::InvalidProjectionShape),
        }
        // Loaded existing owner is the literal fixed-window branch. A future
        // custom-window SessionState must expose its own authenticated geometry,
        // not pass a guessed cutoff to this method.
        let first_needed = settings.first_needed(MTP_ORIGINAL_WINDOW as i64)
            .map_err(|_|Error::InvalidSize)?;
        let mut plan = OriginalMtpPrefillPlan { residual, tokens, records: Vec::new(), cell0,
            first_needed, max_t: self.max_t, sync };
        if sync == OriginalMtpPrefillSync::Once && !tokens.is_empty() {
            let n = tokens.len();
            let bytes = n.checked_mul(PUBLIC_RECORD_WORDS * 4).ok_or(Error::InvalidSize)?;
            plan.records.try_reserve_exact(bytes).map_err(|_|Error::HostAllocation)?;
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
        &mut self, ring: &mut MtpOriginalInt8<'ctx>, prior: &MtpInt8Snapshot, upto: i64,
    ) -> Result<()> {
        self.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if ring.max_t != self.max_t { return Err(Error::InvalidQwenShape); }
        let Some(plan) = OriginalMtpResumePlan::from_ring(ring, upto)? else { return Ok(()); };
        ring.validate_snapshot(prior)?;
        if prior.0.end < upto as usize ||
            ring.current.as_ref().is_none_or(|current|!Rc::ptr_eq(&current.0, &prior.0)) {
            return Err(Error::InvalidQwenShape);
        }
        let physical = ring.retain_physical_resources()?;
        let module = Rc::clone(self.full.as_ref().ok_or(Error::ContextPoisoned)?.inner.modules
            .first().ok_or(Error::ContextPoisoned)?);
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
                copies[count] = (ring.sub(i, slot * page_bytes, bytes)?,
                    ring.mapped()?.address(HOST_OFFSETS[i] + block * page_bytes, bytes)?, bytes);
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
            self.failed = true; ring.failed = true;
            self.context.poison(); self.context.retain_driver();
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
        &mut self, ring: &mut MtpOriginalInt8<'ctx>, prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>, selection: NativeHeadSelection, accepted_row: usize,
        settings: &DraftSettings, min_probability: f32, policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        drafts: &mut [i32], probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.validate_public_output_extent(drafts, probabilities.as_deref())?;
        let completion = self.draft_from_verifier(ring, prior, window, selection, accepted_row,
            settings.max_drafts(), min_probability, policy, coupled)?;
        completion.validate_current(ring)?;
        self.copy_public_draft_output(&completion, drafts, probabilities)?;
        Ok(completion)
    }

    /// Existing direct first-round executor makes T real synchronous D2D copies
    /// of the authentic single-row verifier R, then stages T copies of its real
    /// matching head token. Caller shape errors are refused BEFORE those copies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_first_public(
        &mut self, ring: &mut MtpOriginalInt8<'ctx>, prior: &MtpInt8Snapshot,
        window: OriginalVerifyWindow<'ctx>, selection: NativeHeadSelection, rows: usize,
        settings: &DraftSettings, min_probability: f32, policy: &OriginalMtpFullPolicy,
        coupled: Option<(SamplerParams, &[i32; 4096])>,
        drafts: &mut [i32], probabilities: Option<&mut [f32]>,
    ) -> Result<CompletedOriginalMtpDraft<'ctx>> {
        self.validate_public_output_extent(drafts, probabilities.as_deref())?;
        if rows == 0 || rows > self.max_t { return Err(Error::InvalidQwenShape); }
        let completion = self.draft_first_from_verifier(ring, prior, window, selection, rows,
            settings.max_drafts(), min_probability, policy, coupled)?;
        completion.validate_current(ring)?;
        self.copy_public_draft_output(&completion, drafts, probabilities)?;
        Ok(completion)
    }
    fn validate_public_output_extent(&self, drafts: &[i32], probabilities: Option<&[f32]>) -> Result<()> {
        self.validate_context(self.context)?;
        // draft0 runs even for max_t==1 and max_drafts<=0. Original array API
        // expects callers to provide this physical word, despite its T-1 prose.
        let extent = self.max_t.saturating_sub(1).max(1);
        if drafts.len() < extent || probabilities.is_some_and(|p|p.len() < extent) {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    fn copy_public_draft_output(&self, completion: &CompletedOriginalMtpDraft<'ctx>,
        drafts: &mut [i32], mut probabilities: Option<&mut [f32]>) -> Result<()> {
        let count = completion.count();
        let extent = self.max_t.saturating_sub(1).max(1);
        if count == 0 || count > extent { return Err(Error::InvalidDriverValue("Original MTP draft count")); }
        for (j, token) in completion.ids().iter().enumerate() {
            drafts[j] = *token;
            if let Some(p) = probabilities.as_deref_mut() { p[j] = completion.probabilities()[j]; }
        }
        for j in count..self.max_t.saturating_sub(1) {
            drafts[j] = 0;
            if let Some(p) = probabilities.as_deref_mut() { p[j] = 0.0; }
        }
        Ok(())
    }
}
