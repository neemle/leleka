//! Moved out of the parent module by STRA-338: impl OriginalQsaMappedJournal (2), impl OriginalQsaMappedJournal.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    pub(crate) fn append_resident_arena(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<OriginalQsaMappedAppend> {
        let t = inputs.rows();
        if inputs.first_position() != prior.next_position() {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_prefix(prior)?;
        stage.validate(self.owner.context)?;
        workspace.validate_context(self.owner.context)?;
        if !(1..=8192).contains(&t)
            || prior.end.checked_add(t).is_none_or(|n| n > crate::serving_context::geometry().cells())
        {
            return Err(Error::InvalidQwenShape);
        }
        let end = prior.end + t;
        let (kh, vh) = inputs.kv_spans(self.owner.context)?;
        let (k, v) = (kh.qwen_address(), vh.qwen_address());
        self.owner.reject_original_span(kh, t * 512 * 4)?;
        self.owner.reject_original_span(vh, t * 512 * 4)?;
        stage.reject_span(kh, t * 512 * 4)?;
        stage.reject_span(vh, t * 512 * 4)?;
        workspace.reject_alias(kh, t * 512 * 4)?;
        workspace.reject_alias(vh, t * 512 * 4)?;
        if prior.end != self.end {
            return Err(Error::InvalidQwenShape);
        }
        let table = stage.table()?;
        if self.stage_table.is_some_and(|old| old != table) {
            return Err(Error::InvalidQwenShape);
        }
        // Whole original mapped storage/staging has fixed addresses. Only new
        // cells are written; preceding prefix bytes remain actual owners.
        let status = stage.status()?;
        status.copy_from(&[0; 4])?;
        let sa = checked(self.owner.context, status, 4)?;
        let rp = self.owner.pools.addresses()?;
        let sp = inputs.kv_stage_spans(self.owner.context)?.map(|h| h.qwen_address());
        if !self.resolver_ready {
            self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(workspace, self.owner.pools.table()?)?;
            self.resolver_ready = true;
        }
        let hp = self.owner.host_addresses()?;
        // Original kv_stage_from_host: shared arena stage belongs to another
        // layer/chunk until the authoritative real mapped prefix is copied.
        let stage_spans = inputs.kv_stage_spans(self.owner.context)?;
        for (i, h) in stage_spans.iter().enumerate() {
            self.owner.reject_original_span(*h, stage_runs()?[i])?;
        }
        let timed = crate::command_profile::enabled();
        let started = std::time::Instant::now();
        stage.copy_prefix(workspace, hp, stage_spans, prior.end.div_ceil(4))?;
        if timed {
            crate::command_profile::add("qsa-kv", 1, "stage copy_prefix (host -> arena stage)", started.elapsed());
        }
        let started = std::time::Instant::now();
        let guard = Arguments::new(vec![Arg::U64(k), Arg::U64(v), Arg::I32((t * 512) as i32), Arg::U64(sa)])?;
        stage.run(workspace, 0, [(t * 512).div_ceil(256) as u32, 1, 1], 256, guard)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(k),
            Arg::U64(v),
            Arg::I64(prior.end as i64),
            Arg::U64(self.owner.pools.table()?),
            Arg::I64(4),
            Arg::U64(rp[0]),
            Arg::U64(rp[1]),
            Arg::U64(rp[2]),
            Arg::U64(rp[3]),
            Arg::U64(sp[0]),
            Arg::U64(sp[1]),
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::U64(hp[0]),
            Arg::U64(hp[1]),
            Arg::U64(hp[2]),
            Arg::U64(hp[3]),
        ])?;
        let scales = Arguments::new(vec![
            Arg::U64(sp[2]),
            Arg::U64(sp[3]),
            Arg::I32(prior.end as i32),
            Arg::I32(end as i32),
            Arg::U64(sa),
        ])?;

        self.owner.current = None;
        self.owner.mapped_current = None;
        stage.run(workspace, 1, [t as u32, 2, 8], 64, args)?;
        stage.run(workspace, 2, [1, 1, 1], 256, scales)?;
        if stage.flags()? != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        if timed {
            crate::command_profile::add("qsa-kv", 2, "append kernels (quantize, write, scales)", started.elapsed());
        }
        self.end = end;
        self.coverage.end.set(end);
        self.stage_table = Some(table);
        self.stage_addresses = Some(sp);
        Ok(OriginalQsaMappedAppend { first: prior.end, rows: t, final_prefix: self.prefix() })
    }
}

impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    /// Fixed device addresses the captured verifier window binds for this layer's streamed INT8 KV:
    /// (resident pools `[k_q, v_q, k_scale, v_scale]`, page table, host copy `[k_q, v_q, k_scale, v_scale]`,
    /// resolver `[table, slot_block, slot_stamp, slot_ref, ctl, miss_block, miss_slot]`, resident page count).
    /// Read only: no coverage, epoch or resolver state changes.
    pub(crate) fn window_kv_addresses(&self) -> Result<([u64; 4], u64, [u64; 4], [u64; 7], usize)> {
        self.validate_context(self.owner.context)?;
        // The captured window launches the resolver against these slots: it must have been reset (zeroed
        // page table / slot stamps) by an owner call first, exactly like the prompt paths do lazily.
        if !self.resolver_ready {
            return Err(Error::InvalidDriverValue(
                "Original verifier producer unavailable: qsa_resolve: the streamed KV resolver was not initialised (reset) before the window capture",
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
        ids: &DeviceBuffer<'_>,
        steps: &DeviceBuffer<'_>,
        t: usize,
    ) -> Result<([u64; 4], u64, usize)> {
        self.validate_prefix(prefix)?;
        w.validate_context(self.owner.context)?;
        if !(1..=3).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let ids = checked(self.owner.context, ids, t * 2051 * 4)?;
        let steps = checked(self.owner.context, steps, t * 16)?;
        let host = self.owner.host_addresses()?;
        let resident = self.owner.pools.addresses()?;
        let table = self.owner.pools.table()?;
        if !self.resolver_ready {
            self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w, table)?;
            self.resolver_ready = true;
        }
        let result = self
            .owner
            .resolver
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .resolve(w, table, ids, steps, t, host, resident);
        if result.is_err() && self.owner.context.is_poisoned() {
            self.failed = true;
        }
        result?;
        Ok((resident, table, prefix.end))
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
