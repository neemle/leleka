//! Entry point of the original MTP prefill: records the draft KV of a row range into the draft ring, admitting the
//! call, staging weights with disjointness proofs, walking the blocks, and reading back the changed pages.

use super::{
    Admit, AppendBlock, Block, BufferHandle, Call, CompletedDraftKv, DeviceBuffer, DraftKvFallback, DraftKvOutcome,
    DraftKvPolicy, DraftKvSources, Error, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MtpInt8Snapshot, MtpOriginalInt8,
    NativeBatchWorkspace, OriginalDeviceResidual, OriginalMtpPrefill, OriginalMtpPrefillWeights, OriginalPromptRows,
    OriginalPromptSpan, PAGE_BYTES, Page, PageRuns, Pages, PrefillRows, Rc, RecordRun, Region, Result, Snapshot, Stage,
    Staged, WIDTHS, weight_extents, zero_bytes,
};

/// The weights in the order of `weight_extents`.
fn weight_refs<'a, 'c>(w: &OriginalMtpPrefillWeights<'a, 'c>) -> [&'a DeviceBuffer<'c>; 10] {
    [
        w.embedding_norm,
        w.embedding_fc,
        w.hidden_norm,
        w.hidden_fc,
        w.gr_norm,
        w.gr_down,
        w.gr_up,
        w.key,
        w.value,
        w.key_norm,
    ]
}

impl<'ctx> OriginalMtpPrefill<'ctx> {
    /// Records the draft KV of `rows` into the draft ring: admits the call, stages the weights and walks the blocks.
    pub fn record<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        rows: PrefillRows<'_>,
        sources: DraftKvSources<'_, '_>,
    ) -> Result<DraftKvOutcome> {
        let DraftKvSources { prior, policy, weights, embedding } = sources;
        let PrefillRows { tokens, cell0, first_needed } = rows;
        let call = Call { prior, tokens, cell0, first_needed, policy, weights: &weights, embedding: &embedding };
        let lane = RecordRun { workspace: &mut *run.workspace, ring: &mut *run.ring, cancelled: &mut *run.cancelled };
        self.record_call(residual, lane, &call)
    }
    fn record_call(
        &mut self,
        residual: &mut OriginalDeviceResidual<'_, '_, 'ctx>,
        lane: RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        call: &Call<'_>,
    ) -> Result<DraftKvOutcome> {
        let RecordRun { workspace, ring, cancelled } = lane;
        let r0 = match self.admit(residual, workspace, ring, call)? {
            Admit::Run(r0) => r0,
            Admit::Done(outcome) => return Ok(outcome),
        };
        let rows = residual.lease_mut();
        let staged = match self.stage(rows, workspace, ring, (call, r0))? {
            Stage::Ready(staged) => staged,
            Stage::Done(outcome) => return Ok(outcome),
        };
        self.record_blocks(rows, RecordRun { workspace, ring, cancelled }, call, &staged)
    }
    /// The fallbacks and refusals that precede any device work.
    fn admit(
        &self,
        residual: &OriginalDeviceResidual<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        call: &Call<'_>,
    ) -> Result<Admit> {
        if let Some(fallback) = Self::fallback_for(call.policy, call.tokens) {
            return Ok(Admit::Done(DraftKvOutcome::Fallback(fallback)));
        }
        Self::reject_bad_rope(call.policy)?;
        self.validate_inputs(residual, workspace, ring, call)?;
        let r0 = call.first_needed.saturating_sub(call.cell0);
        if r0 >= call.tokens.len() {
            return Ok(Admit::Done(DraftKvOutcome::Skipped));
        }
        Ok(Admit::Run(r0))
    }
    pub(in super::super) fn fallback_for(policy: &DraftKvPolicy, tokens: &[i32]) -> Option<DraftKvFallback> {
        if policy.disabled {
            return Some(DraftKvFallback::Disabled);
        }
        if tokens.is_empty() {
            return Some(DraftKvFallback::Empty);
        }
        if policy.mode != 0 || policy.hybrid || policy.rotated || policy.q4 {
            return Some(DraftKvFallback::UnsupportedStorage);
        }
        if policy.alternate_f16 {
            return Some(DraftKvFallback::AlternateF16);
        }
        if policy.rope_table_enabled || policy.multimodal_positions {
            return Some(DraftKvFallback::UnsupportedRopeTable);
        }
        None
    }
    pub(in super::super) fn reject_bad_rope(policy: &DraftKvPolicy) -> Result<()> {
        let scales = [policy.theta_scale, policy.freq_scale, policy.corr_low, policy.corr_high, policy.ext_factor];
        if scales.iter().chain([&policy.mscale]).any(|x| !x.is_finite())
            || policy.theta_scale <= 0.0
            || policy.freq_scale <= 0.0
            || policy.mscale <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    fn validate_inputs(
        &self,
        residual: &OriginalDeviceResidual<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        call: &Call<'_>,
    ) -> Result<()> {
        let embedding = call.embedding;
        ring.validate_snapshot(call.prior)?;
        workspace.validate_context(self.context)?;
        ring.validate_context(self.context)?;
        if self.shape_rejected(residual, call) {
            return Err(Error::InvalidProjectionShape);
        }
        if call.tokens.iter().any(|t| *t < 0 || *t as usize >= embedding.vocab()) || embedding.width() != self.shape.n {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    fn shape_rejected(&self, residual: &OriginalDeviceResidual<'_, '_, 'ctx>, call: &Call<'_>) -> bool {
        let len = call.tokens.len();
        self.is_failed()
            || !residual.context_matches(self.context)
            || len != residual.rows()
            || len > 8192
            || call.cell0.checked_add(len).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
    }
    /// Q8 tile widths that fit the shared-memory limit of the device.
    fn has_q8_tile(&self) -> bool {
        WIDTHS.into_iter().any(|j| 128 * 76 * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024 <= self.shared_limit as usize)
    }
    /// The region, the staged weights and embedding table, and the proof that none of them alias.
    fn stage(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        first: (&Call<'_>, usize),
    ) -> Result<Stage> {
        let (call, r0) = first;
        let embedding = call.embedding;
        let (region, region_bytes) = rows.draft_kv_region()?;
        let Some(r) = Region::new(region, region_bytes, (call.tokens.len(), r0), &self.shape)? else {
            return Ok(Stage::Done(DraftKvOutcome::Fallback(DraftKvFallback::RegionTooSmall)));
        };
        crate::bringup_trace!("DBG prefill.record: region ok b={} tokens={} r0={r0}", r.b, call.tokens.len());
        if !self.has_q8_tile() {
            return Ok(Stage::Done(DraftKvOutcome::Fallback(DraftKvFallback::NoQ8Tile)));
        }
        let (wh, eh) = self.stage_operands(rows, workspace, call, region)?;
        let (rh, rbytes) = Self::input_span(rows, region, region_bytes)?;
        let staged = Staged { shape: self.shape, r, r0, wh, eh, rh, rbytes, table_bytes: embedding.table.bytes };
        staged.check_ring(ring, region, region_bytes)?;
        crate::bringup_trace!("DBG prefill.record: overlap checks ok");
        Ok(Stage::Ready(staged))
    }
    fn stage_operands(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'ctx>,
        call: &Call<'_>,
        region: BufferHandle,
    ) -> Result<([BufferHandle; 10], BufferHandle)> {
        let (refs, embedding) = (&weight_refs(call.weights), call.embedding);
        let mut wh = [region; 10];
        let extents = weight_extents(&self.shape);
        for i in 0..10 {
            wh[i] = self.weight(rows, workspace, refs[i], extents[i]).map_err(|e| {
                crate::bringup_trace!("DBG prefill.record: weight {i} err {e:?}");
                e
            })?;
        }
        crate::bringup_trace!("DBG prefill.record: 10 weights staged");
        let eh = self.weight(rows, workspace, embedding.table, embedding.table.bytes).map_err(|e| {
            crate::bringup_trace!("DBG prefill.record: embedding table err {e:?}");
            e
        })?;
        crate::bringup_trace!("DBG prefill.record: embedding table staged");
        Self::check_weights_disjoint(refs)?;
        Self::check_embedding_disjoint(refs, eh, embedding.table.bytes)?;
        Ok((wh, eh))
    }
    fn check_weights_disjoint(refs: &[&DeviceBuffer<'_>; 10]) -> Result<()> {
        for (i, a) in refs.iter().enumerate() {
            for b in refs.iter().take(i) {
                let ah = a.handle.ok_or_else(|| {
                    crate::bringup_trace!("DBG prefill.record: weight_ref a.handle is None (i={i})");
                    Error::ContextPoisoned
                })?;
                let bh = b.handle.ok_or_else(|| {
                    crate::bringup_trace!("DBG prefill.record: weight_ref b.handle is None (i={i})");
                    Error::ContextPoisoned
                })?;
                if ah.overlaps(a.bytes, bh, b.bytes) && !(ah.qwen_address() == bh.qwen_address() && a.bytes == b.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    fn check_embedding_disjoint(refs: &[&DeviceBuffer<'_>; 10], eh: BufferHandle, table_bytes: usize) -> Result<()> {
        for b in refs {
            let h = b.handle.ok_or_else(|| {
                crate::bringup_trace!("DBG prefill.record: weight b.handle is None (embedding overlap)");
                Error::ContextPoisoned
            })?;
            if eh.overlaps(table_bytes, h, b.bytes)
                && !(eh.qwen_address() == h.qwen_address() && table_bytes == b.bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// Actual input residual lies outside the region being overwritten.
    fn input_span(
        rows: &OriginalPromptRows<'_, '_, '_>,
        region: BufferHandle,
        region_bytes: usize,
    ) -> Result<(BufferHandle, usize)> {
        let (rh, rbytes) = rows.common_span(OriginalPromptSpan::R).map_err(|e| {
            crate::bringup_trace!("DBG prefill.record: common_span(R) err {e:?}");
            e
        })?;
        crate::bringup_trace!("DBG prefill.record: weights vs embedding overlap ok, R span ok");
        if rh.overlaps(rbytes, region, region_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((rh, rbytes))
    }
    /// Walks the blocks and publishes the completed range (or the cancellation).
    fn record_blocks(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        lane: RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        call: &Call<'_>,
        staged: &Staged,
    ) -> Result<DraftKvOutcome> {
        let RecordRun { workspace, ring, cancelled } = lane;
        let generation = ring.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let (end, first) = (call.cell0 + call.tokens.len(), call.cell0 + staged.r0);
        let first_page = first / 4;
        let (pages, mut changed) = Self::prepare_pages(call.prior, end, first_page)?;
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        Self::restore_ring(workspace, ring, call.prior)?;
        let each = RecordRun { workspace: &mut *workspace, ring: &mut *ring, cancelled: &mut *cancelled };
        if let Some(outcome) = self.record_each(rows, each, call, staged)? {
            return Ok(outcome);
        }
        Self::read_back(ring, &mut changed, first_page)?;
        Ok(Self::finish(ring, pages, changed, (first, end, generation)))
    }
    fn record_each(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        lane: RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        call: &Call<'_>,
        staged: &Staged,
    ) -> Result<Option<DraftKvOutcome>> {
        let RecordRun { workspace, ring, cancelled } = lane;
        let embedding = call.embedding;
        let len = call.tokens.len();
        for b0 in (staged.r0..len).step_by(staged.r.b) {
            let blk = Block { st: staged, nb: staged.r.b.min(len - b0), b0, c0: call.cell0 + b0 };
            crate::bringup_trace!("DBG prefill.record: block b0={b0} nb={} c0={}", blk.nb, blk.c0);
            if cancelled() {
                return Ok(Some(DraftKvOutcome::Cancelled));
            }
            let (kc, vc) = self.compute_block(rows, workspace, &blk, (call, embedding))?;
            if cancelled() {
                return Ok(Some(DraftKvOutcome::Cancelled));
            }
            self.append_block(rows, workspace, ring, AppendBlock { blk: &blk, kv: (kc, vc) })?;
            if cancelled() {
                return Ok(Some(DraftKvOutcome::Cancelled));
            }
        }
        Ok(None)
    }
    /// The pages below the first needed cell are shared with `prior`; the others are zeroed and filled by the blocks.
    pub(in super::super) fn prepare_pages(
        prior: &MtpInt8Snapshot,
        end: usize,
        first_page: usize,
    ) -> Result<(Vec<Rc<Page>>, Vec<PageRuns>)> {
        let page_count = end.div_ceil(4);
        let mut pages = Vec::new();
        pages.try_reserve_exact(page_count).map_err(|_| Error::HostAllocation)?;
        let mut changed = Vec::new();
        changed.try_reserve_exact(page_count - first_page).map_err(|_| Error::HostAllocation)?;
        for p in 0..page_count {
            if p < first_page {
                if let Some(page) = prior.0.pages.get(p) {
                    pages.push(page.clone());
                    continue;
                }
            }
            let runs = Self::zero_runs()?;
            if p < first_page {
                pages.push(Rc::new(Page { runs: runs.map(Vec::into_boxed_slice) }));
            } else {
                changed.push(runs);
            }
        }
        Ok((pages, changed))
    }
    fn zero_runs() -> Result<PageRuns> {
        let mut runs: PageRuns = std::array::from_fn(|_| Vec::new());
        for (i, n) in PAGE_BYTES.into_iter().enumerate() {
            runs[i] = zero_bytes(n)?;
        }
        Ok(runs)
    }
    /// Genuine idle dependency before this stream can mutate the real drafter KV.
    fn restore_ring(
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
    ) -> Result<()> {
        crate::bringup_trace!("DBG prefill.record: pages ready, ring.execute(idle)");
        ring.execute(workspace, Vec::new()).map_err(|e| {
            crate::bringup_trace!("DBG prefill.record: ring.execute err {e:?}");
            e
        })?; // genuine global + shared drafter stream idle, even identical snapshot
        ring.restore(workspace, prior).map_err(|e| {
            crate::bringup_trace!("DBG prefill.record: ring.restore err {e:?}");
            e
        })?;
        crate::bringup_trace!("DBG prefill.record: ring restored");
        ring.current = None;
        Ok(())
    }
    fn read_back(ring: &MtpOriginalInt8<'ctx>, changed: &mut [PageRuns], first_page: usize) -> Result<()> {
        let mapped = ring.mapped()?;
        for (p, runs) in changed.iter_mut().enumerate() {
            for (i, n) in PAGE_BYTES.into_iter().enumerate() {
                mapped.read_into(HOST_OFFSETS[i] + (first_page + p) * n, &mut runs[i])?;
            }
        }
        Ok(())
    }
    pub(in super::super) fn finish(
        ring: &mut MtpOriginalInt8<'ctx>,
        mut pages: Vec<Rc<Page>>,
        changed: Vec<PageRuns>,
        range: (usize, usize, u64),
    ) -> DraftKvOutcome {
        let (first, end, generation) = range;
        for runs in changed {
            pages.push(Rc::new(Page { runs: runs.map(Vec::into_boxed_slice) }));
        }
        let snapshot = MtpInt8Snapshot(Rc::new(Snapshot {
            origin: ring.origin.clone(),
            pages: Pages::from_vec(pages),
            end,
            checked: std::cell::Cell::new(false),
        }));
        ring.current = Some(snapshot.clone());
        ring.generation = generation;
        DraftKvOutcome::Completed(CompletedDraftKv { snapshot, first_materialized: first, end, generation })
    }
}
