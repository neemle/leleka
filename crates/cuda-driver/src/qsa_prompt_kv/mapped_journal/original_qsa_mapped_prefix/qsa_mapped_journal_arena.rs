//! Arena-chunk side of the mapped K/V journal: prompt append with the host-to-stage prefix copy, the streamed-KV
//! resolver (reset, resolve, window addresses) and alias checks.

use super::super::original_qsa_mapped_journal::AppendPlan;
use super::{
    DeviceBuffer, Error, NativeBatchWorkspace, OriginalQsaMappedAppend, OriginalQsaMappedJournal,
    OriginalQsaMappedPrefix, OriginalQsaResidentTransport, PoolAddresses, Result, SelectedRows, checked, stage_runs,
};

impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    /// Whole original mapped storage/staging has fixed addresses. Only new cells are written; preceding prefix bytes
    /// remain actual owners.
    pub(crate) fn append_resident_arena(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<OriginalQsaMappedAppend> {
        let (plan, table) = self.arena_plan(workspace, stage, prior, inputs)?;
        let timed = crate::command_profile::enabled();
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = std::time::Instant::now();
        self.run_append(workspace, stage, &plan)?;
        if timed {
            crate::command_profile::add("qsa-kv", 2, "append kernels (quantize, write, scales)", started.elapsed());
        }
        Ok(self.finish_append(&plan, table, Some(plan.sp)))
    }
    /// Admits the append, resets the resolver, copies the host prefix into the stage and returns the append plan and
    /// the stage table.
    fn arena_plan(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<(AppendPlan, u64)> {
        let t = inputs.rows();
        let end = self.admit_append(workspace, stage, prior, (inputs.first_position(), t))?;
        let (kh, vh) = inputs.kv_spans(self.owner.context)?;
        self.reject_kv_spans(workspace, stage, (kh, vh), t)?;
        let table = self.check_prior_and_table(stage, prior)?;
        let sa = Self::zero_stage_status(stage, self.owner.context)?;
        let rp = self.owner.pools.addresses()?;
        let (sp, hp) = self.stage_arena(workspace, stage, inputs, prior.end)?;
        let kv = [kh.qwen_address(), vh.qwen_address()];
        Ok((AppendPlan { kv, sa, rp, sp, hp, prior_end: prior.end, end, t }, table))
    }
    /// The stage span addresses and the host addresses, after the resolver reset and the host-to-stage prefix copy.
    fn stage_arena(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
        prior_end: usize,
    ) -> Result<([u64; 4], [u64; 4])> {
        let sp = inputs.kv_stage_spans(self.owner.context)?.map(|h| h.qwen_address());
        self.reset_resolver_once(workspace)?;
        let hp = self.owner.host_addresses()?;
        let stage_spans = inputs.kv_stage_spans(self.owner.context)?;
        self.stage_prefix_from_host(workspace, stage, (hp, stage_spans), prior_end)?;
        Ok((sp, hp))
    }
    /// Original kv_stage_from_host: shared arena stage belongs to another layer/chunk until the authoritative real
    /// mapped prefix is copied.
    fn stage_prefix_from_host(
        &self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        (hp, stage_spans): ([u64; 4], [crate::ffi::BufferHandle; 4]),
        prior_end: usize,
    ) -> Result<()> {
        for (i, h) in stage_spans.iter().enumerate() {
            self.owner.reject_original_span(*h, stage_runs(self.owner.context.serving_geometry())?[i])?;
        }
        let timed = crate::command_profile::enabled();
        let started = std::time::Instant::now();
        stage.copy_prefix(workspace, hp, stage_spans, prior_end.div_ceil(4))?;
        if timed {
            crate::command_profile::add("qsa-kv", 1, "stage copy_prefix (host -> arena stage)", started.elapsed());
        }
        Ok(())
    }
}

/// The addresses of one streamed layer's window KV, in the order of `window_kv_addresses`.
pub(crate) type WindowKvAddresses = ([u64; 4], u64, [u64; 4], [u64; 7], usize);

impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    /// Fixed device addresses the captured verifier window binds for this layer's streamed INT8 KV:
    /// (resident pools `[k_q, v_q, k_scale, v_scale]`, page table, host copy `[k_q, v_q, k_scale, v_scale]`,
    /// resolver `[table, slot_block, slot_stamp, slot_ref, ctl, miss_block, miss_slot]`, resident page count).
    /// Read only: no coverage, epoch or resolver state changes.
    pub(crate) fn window_kv_addresses(&self) -> Result<WindowKvAddresses> {
        self.validate_context(self.owner.context)?;
        // The captured window launches the resolver against these slots: it must have been reset (zeroed
        // page table / slot stamps) by an owner call first, exactly like the prompt paths do lazily.
        if !self.resolver_ready {
            return Err(Error::InvalidDriverValue(
                "Original verifier producer unavailable: qsa_resolve: the streamed KV resolver was not initialised \
                 (reset) before the window capture",
            ));
        }
        let table = self.owner.pools.table()?;
        let r = self.owner.resolver.as_ref().ok_or(Error::ContextPoisoned)?;
        let resolver = r.window_addresses(table)?;
        Ok((self.owner.pools.addresses()?, table, self.owner.host_addresses()?, resolver, r.n_slots()))
    }
    /// Initialise the streamed-KV resolver if no owner call has done so yet, exactly as the first prompt append
    /// does lazily (`append_resident_arena`). A ONE-token prompt runs no append before the first verifier window,
    /// so the serve path calls this for every layer before the window capture. Unlike `reset` it changes neither
    /// the epoch, the coverage nor the reachable end: every prefix minted before stays valid. Idempotent.
    pub fn ensure_resolver(&mut self, w: &mut NativeBatchWorkspace<'ctx>) -> Result<()> {
        self.validate_context(self.owner.context)?;
        w.validate_context(self.owner.context)?;
        if self.resolver_ready {
            return Ok(());
        }
        let table = self.owner.pools.table()?;
        let result = self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w, table);
        if result.is_err() && self.owner.context.is_poisoned() {
            self.failed = true;
        }
        result?;
        self.resolver_ready = true;
        Ok(())
    }
    /// Whether the streamed-KV resolver has been initialised (the window capture requires it).
    pub fn resolver_ready(&self) -> bool {
        self.resolver_ready
    }
    pub(crate) fn resolved_addresses(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        prefix: &OriginalQsaMappedPrefix,
        inputs: &crate::QsaAttentionInputs<'_, '_>,
    ) -> Result<([u64; 4], u64, usize)> {
        let (ids, steps, t) = (inputs.ids, inputs.steps, inputs.t);
        self.validate_prefix(prefix)?;
        w.validate_context(self.owner.context)?;
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let ids = checked(self.owner.context, ids, t * 2051 * 4)?;
        let steps = checked(self.owner.context, steps, t * 16)?;
        let host = self.owner.host_addresses()?;
        let (resident, table) = (self.owner.pools.addresses()?, self.owner.pools.table()?);
        self.resolve_streamed(w, (ids, steps, t), (host, resident, table))?;
        Ok((resident, table, prefix.end))
    }
    /// Resets the resolver the first time, then resolves `(ids, steps, t)`; a poisoned context marks the journal
    /// failed.
    fn resolve_streamed(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        (ids, steps, t): (u64, u64, usize),
        (host, resident, table): ([u64; 4], [u64; 4], u64),
    ) -> Result<()> {
        if !self.resolver_ready {
            self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w, table)?;
            self.resolver_ready = true;
        }
        let resolver = self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?;
        let result =
            resolver.resolve(w, table, SelectedRows { ids, steps, row_count: t }, PoolAddresses { host, resident });
        if result.is_err() && self.owner.context.is_poisoned() {
            self.failed = true;
        }
        result
    }
    pub(crate) fn reject_alias(&self, b: &DeviceBuffer<'_>) -> Result<()> {
        self.owner.reject_alias(b)
    }
    /// Resident pages (VRAM slots) of this layer's streamed KV (`--kv-resident` / 4).
    pub fn resident_pages(&self) -> usize {
        self.owner.resident_pages()
    }
    /// `kv_stream_counters` of this layer (synchronous; the Original prints them at the end of a request).
    pub fn stream_counters(&self) -> Result<crate::KvStreamCounters> {
        self.validate_context(self.owner.context)?;
        self.owner.resolver.as_ref().ok_or(Error::ContextPoisoned)?.counters()
    }
}
