//! Prefix lineage of the mapped K/V journal: prefix and append receipts, rollback, accept, reset, window publication,
//! conversion from QsaPromptKv, close, and the side-stream prefetch of the layer prefix copy.

use super::{
    Cell, Context, Coverage, Error, NativeBatchWorkspace, OriginalDeviceGrRead, OriginalQsaMappedAppend,
    OriginalQsaMappedJournal, OriginalQsaMappedPrefix, OriginalQsaResidentTransport, QsaKvOwnerId, QsaPromptKv, Rc,
    Result, stage_runs,
};

impl OriginalQsaMappedPrefix {
    pub fn next_position(&self) -> usize {
        self.end
    }
    pub fn owner_id(&self) -> QsaKvOwnerId {
        self.origin.clone()
    }
    pub fn validate_retained(&self, context: &Context<'_>) -> Result<()> {
        if self.end > context.serving_geometry().cells() || self.end > self.coverage.end.get() {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
impl OriginalQsaMappedAppend {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn first_position(&self) -> usize {
        self.first
    }
    pub fn prefix_after(&self, row: usize) -> Result<OriginalQsaMappedPrefix> {
        if row >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        let end = self.first + row + 1;
        if end > self.final_prefix.coverage.end.get() {
            return Err(Error::InvalidQwenShape);
        }
        Ok(OriginalQsaMappedPrefix { end, ..self.final_prefix.clone() })
    }
    pub fn final_prefix(&self) -> &OriginalQsaMappedPrefix {
        &self.final_prefix
    }
}
impl<'ctx> QsaPromptKv<'ctx> {
    /// Actual fresh owner only. Existing immutable snapshot APIs are not silently
    /// promoted to resident storage, nor used after this consuming handoff.
    pub fn into_original_mapped_journal(self) -> Result<OriginalQsaMappedJournal<'ctx>> {
        self.validate()?;
        if self.current.is_some() || self.mapped_current.is_some() {
            return Err(Error::InvalidQwenShape);
        }
        Ok(OriginalQsaMappedJournal {
            owner: self,
            epoch: 0,
            coverage: Rc::new(Coverage { end: Cell::new(0) }),
            end: 0,
            stage_table: None,
            stage_addresses: None,
            resolver_ready: false,
            failed: false,
        })
    }
}
impl<'ctx> OriginalQsaMappedJournal<'ctx> {
    pub fn owner_id(&self) -> QsaKvOwnerId {
        self.owner.owner_id()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.owner.allocated_bytes()
    }
    pub fn mapped_host_bytes(&self) -> usize {
        self.owner.pinned_host_bytes()
    }
    pub fn next_position(&self) -> usize {
        self.end
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.owner.is_failed()
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.owner.validate_context(c)?;
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub fn empty_prefix(&self) -> Result<OriginalQsaMappedPrefix> {
        self.validate_context(self.owner.context)?;
        if self.end != 0 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(self.prefix())
    }
    pub(in super::super) fn prefix(&self) -> OriginalQsaMappedPrefix {
        OriginalQsaMappedPrefix {
            origin: self.owner.owner_id(),
            epoch: self.epoch,
            coverage: self.coverage.clone(),
            end: self.end,
        }
    }
    /// The prefix currently reachable through this journal (its committed end), for session lineage after a
    /// verifier accepted-prefix commit. The journal is the sole authority; this mints no append or copy.
    pub fn current_prefix(&self) -> Result<OriginalQsaMappedPrefix> {
        self.validate_context(self.owner.context)?;
        Ok(self.prefix())
    }
    pub fn validate_prefix(&self, p: &OriginalQsaMappedPrefix) -> Result<()> {
        self.validate_context(self.owner.context)?;
        if !p.origin.same_owner(&self.owner.owner_id())
            || p.epoch != self.epoch
            || p.end > p.coverage.end.get()
            || p.end > self.end
            || p.end > self.owner.context.serving_geometry().cells()
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub fn rollback(&mut self, w: &mut NativeBatchWorkspace<'ctx>, p: &OriginalQsaMappedPrefix) -> Result<()> {
        self.validate_prefix(p)?;
        w.validate_context(self.owner.context)?;
        // Every producer has drained before coverage changes. Positional rejected
        // cells remain initialized but become unreachable through genuine bounds.
        self.owner.context.synchronize().map_err(|e| {
            self.failed = true;
            e
        })?;
        // Original commit/rewind changes reachable end only. Future cached cells
        // are excluded by the actual prefix bound; the next real append rewrites
        // its exact cell in both mapped and resident pools. No extra clock reset.
        self.coverage.end.set(self.coverage.end.get().min(p.end));
        self.coverage = Rc::new(Coverage { end: Cell::new(p.end) });
        self.end = p.end;
        Ok(())
    }
    pub fn accept_prefix(
        &mut self,
        w: &mut NativeBatchWorkspace<'ctx>,
        batch: &OriginalQsaMappedAppend,
        accepted: usize,
    ) -> Result<OriginalQsaMappedPrefix> {
        if accepted > batch.rows || self.end != batch.first + batch.rows {
            return Err(Error::InvalidQwenShape);
        }
        self.validate_prefix(&batch.final_prefix)?;
        let p = OriginalQsaMappedPrefix { end: batch.first + accepted, ..batch.final_prefix.clone() };
        self.rollback(w, &p)?;
        Ok(self.prefix())
    }
    pub fn reset(&mut self, w: &mut NativeBatchWorkspace<'ctx>) -> Result<OriginalQsaMappedPrefix> {
        self.validate_context(self.owner.context)?;
        let epoch = self.epoch.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        w.validate_context(self.owner.context)?;
        self.owner.resolver.as_mut().ok_or(Error::ContextPoisoned)?.reset(w, self.owner.pools.table()?)?;
        self.coverage.end.set(0);
        self.coverage = Rc::new(Coverage { end: Cell::new(0) });
        self.epoch = epoch;
        self.end = 0;
        self.stage_table = None;
        self.stage_addresses = None;
        self.resolver_ready = true;
        Ok(self.prefix())
    }
    /// Host publication of the K/V rows a verifier window appended on the GPU (`mtp_original_append` writes the
    /// resident pool and the host copy per row): the reachable end moves from `position` to `position + keep`. Rows
    /// past `keep` stay initialised but unreachable, as after `rollback`. Only the accepted-prefix commit calls this,
    /// after its commit graph drained.
    pub(crate) fn publish_window_rows(&mut self, position: usize, keep: usize) -> Result<()> {
        self.validate_context(self.owner.context)?;
        let end = position.checked_add(keep).ok_or(Error::InvalidSize)?;
        if keep == 0 || self.end != position || end > self.owner.context.serving_geometry().cells() {
            return Err(Error::InvalidQwenShape);
        }
        self.end = end;
        self.coverage.end.set(end);
        Ok(())
    }
    pub(crate) fn reject_span(&self, h: crate::ffi::BufferHandle, n: usize) -> Result<()> {
        self.owner.reject_original_span(h, n)
    }
    pub(crate) fn completed_addresses(
        &self,
        stage: &OriginalQsaResidentTransport<'ctx>,
        p: &OriginalQsaMappedPrefix,
        inputs: &crate::qsa_prompt_index::OriginalQsaResidentSelection<'_, '_, '_, '_, '_, 'ctx>,
    ) -> Result<([u64; 4], u64, usize)> {
        self.validate_prefix(p)?;
        stage.validate(self.owner.context)?;
        let table = stage.table()?;
        if self.stage_table != Some(table)
            || self.stage_addresses != Some(inputs.kv_stage_spans(self.owner.context)?.map(|h| h.qwen_address()))
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok((inputs.kv_stage_spans(self.owner.context)?.map(|h| h.qwen_address()), table, p.end))
    }
    pub fn close(self) -> Result<()> {
        self.owner.close()
    }
    /// Start the KV prefix copy of the layer that is about to run on a side stream (`LELEKA_PREFILL_QSA_PREFETCH`, see
    /// `OriginalQsaResidentTransport::begin_prefix`): the same copy `append_resident_arena` makes, from the same host
    /// mirror into the same stage spans, started before the layer's projections and indexer. Nothing changes when the
    /// switch is off. `read` is the layer's read lease; `prior` the prefix `append_resident_arena` will be given.
    pub fn begin_stage_prefix(
        &self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
    ) -> Result<()> {
        if !OriginalQsaResidentTransport::prefetch_enabled() {
            return Ok(());
        }
        self.check_prefetch(workspace, stage, prior, read)?;
        let geometry = self.owner.context.serving_geometry();
        let model = (geometry, self.owner.context.dims());
        let stage_spans = crate::qsa_prompt_index::kv_stage_spans_of(model, read, read.rows())?;
        for (i, h) in stage_spans.iter().enumerate() {
            self.owner.reject_original_span(*h, stage_runs(geometry)?[i])?;
        }
        let hp = self.owner.host_addresses()?;
        stage.begin_prefix(workspace, hp, stage_spans, prior.end.div_ceil(4))
    }
    /// The prefetch inputs belong to this journal's context and the prior prefix ends where the journal does.
    fn check_prefetch(
        &self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        prior: &OriginalQsaMappedPrefix,
        read: &OriginalDeviceGrRead<'_, '_, 'ctx>,
    ) -> Result<()> {
        self.validate_prefix(prior)?;
        stage.validate(self.owner.context)?;
        workspace.validate_context(self.owner.context)?;
        if !read.context_matches(self.owner.context) {
            return Err(Error::ContextMismatch);
        }
        if prior.end != self.end {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
