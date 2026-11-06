//! The group loop of `OriginalMtpScalarPrefill::record_impl` (STRA-338): the page and record staging, the per-group
//! graph capture and enqueue, and the publication of the completed range.

#[allow(unused_imports)]
use super::*;

/// Fills the `[tokens n][steps4*n][positions24*n]` records of a prompt.
fn fill_records(rec: &mut [u8], tokens: &[i32], cell0: usize) {
    let n = tokens.len();
    for (i, token) in tokens.iter().enumerate() {
        let cell = cell0 + i;
        rec[i * 4..i * 4 + 4].copy_from_slice(&token.to_le_bytes());
        for (j, v) in [cell, cell + 1, (cell + 1) / 4, cell + 1].into_iter().enumerate() {
            let off = (n + i * 4 + j) * 4;
            rec[off..off + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
        for h in 0..24 {
            let off = (n * 5 + i * 24 + h) * 4;
            rec[off..off + 4].copy_from_slice(&(cell as i32).to_le_bytes());
        }
    }
}

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    /// Stages the pages and records, restores the ring and records every group; publishes the completed range.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn record_groups(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        at: (&ScalarCall<'_>, usize),
        operands: (&ScalarStaged, &Rc<OriginalMtpRetainedScalarWeights<'ctx>>, &OriginalMtpEmbedding<'_, 'ctx>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        let (call, first_group) = at;
        let generation = ring.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let (first, end) = (call.cell0 + first_group, call.cell0 + call.tokens.len());
        let first_page = first / 4;
        let (pages, changed) = OriginalMtpPrefill::prepare_pages(call.prior, end, first_page)?;
        // Literal prefill records [tokens n][steps4*n][positions24*n], one upload.
        let (rec_h, rec) = self.build_records(call)?;
        let mut staging = vec![(rec_h, rec)];
        let mut cmds = Vec::new();
        cmds.try_reserve(128).map_err(|_| Error::HostAllocation)?;
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        self.restore_and_upload(workspace, ring, call, &mut staging)?;
        if let Some(outcome) =
            self.run_groups(rows, workspace, ring, (call, operands), (rec_h, &mut cmds), cancelled)?
        {
            return Ok(outcome);
        }
        self.complete(rows, workspace, ring, call, (pages, changed), (first_page, first, end, generation), cancelled)
    }
    fn build_records(&self, call: &ScalarCall<'_>) -> Result<(BufferHandle, Vec<u8>)> {
        let mut rec = zero_bytes(call.tokens.len() * 29 * 4)?;
        fill_records(&mut rec, call.tokens, call.cell0);
        let rb = self.records.as_ref().ok_or(Error::ContextPoisoned)?;
        let rec_h = rb.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(rb.bytes, 0, rec.len())?;
        Ok((rec_h, rec))
    }
    fn restore_and_upload(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        call: &ScalarCall<'_>,
        staging: &mut Vec<(BufferHandle, Vec<u8>)>,
    ) -> Result<()> {
        ring.execute(workspace, Vec::new())?;
        ring.restore(workspace, call.prior)?;
        ring.current = None;
        if !call.policy.per_group_sync {
            self.upload_records(staging)?;
        } else {
            self.upload_records(&mut Vec::new())?;
        }
        staging.clear();
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn run_groups(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        ctx: (
            &ScalarCall<'_>,
            (&ScalarStaged, &Rc<OriginalMtpRetainedScalarWeights<'ctx>>, &OriginalMtpEmbedding<'_, 'ctx>),
        ),
        buf: (BufferHandle, &mut Vec<ScalarCommand>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<DraftKvOutcome>> {
        let (call, operands) = ctx;
        let (rec_h, cmds) = buf;
        let n = call.tokens.len();
        for (group, c) in (0..n).step_by(self.max_t).enumerate() {
            let t = self.max_t.min(n - c);
            if call.cell0 + c + t <= call.first_needed {
                continue;
            }
            let at = (group, c, t);
            if let Some(o) =
                self.run_group(rows, workspace, ring, (call, operands), (at, rec_h, &mut *cmds), cancelled)?
            {
                return Ok(Some(o));
            }
        }
        Ok(None)
    }
    #[allow(clippy::too_many_arguments)]
    fn run_group(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        ctx: (
            &ScalarCall<'_>,
            (&ScalarStaged, &Rc<OriginalMtpRetainedScalarWeights<'ctx>>, &OriginalMtpEmbedding<'_, 'ctx>),
        ),
        buf: ((usize, usize, usize), BufferHandle, &mut Vec<ScalarCommand>),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<DraftKvOutcome>> {
        let (call, (st, retained, embedding)) = ctx;
        let (at, rec_h, cmds) = buf;
        let (group, c, t) = at;
        let io = self.group_io(t)?;
        let mut copies = Self::group_copies(&io, rec_h, (st.rh, st.rbytes), (call.tokens.len(), c, t))?;
        if self.needs_capture(t, call.policy.per_group_sync)? {
            let cap = Cap { io, wh: &st.wh, eh: st.eh, t, group, policy: call.policy, ring, embedding };
            self.capture_group(cmds, &cap)?;
        }
        if cancelled() {
            self.drain_graphs(rows, workspace)?;
            return Ok(Some(DraftKvOutcome::Cancelled));
        }
        self.submit_group(rows, workspace, ring, (call, retained), (at, cmds, &mut copies))?;
        Ok(None)
    }
    fn needs_capture(&mut self, t: usize, per_group_sync: bool) -> Result<bool> {
        let key = OriginalGraphKey::MtpPrefill { rows: t as u8, device_inputs: !per_group_sync };
        Ok(self.graphs.as_mut().ok_or(Error::ContextPoisoned)?.find_mut(key)?.is_none())
    }
    fn submit_group(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        ctx: (&ScalarCall<'_>, &Rc<OriginalMtpRetainedScalarWeights<'ctx>>),
        run: ((usize, usize, usize), &mut Vec<ScalarCommand>, &mut [ScalarCommand; 4]),
    ) -> Result<()> {
        let (call, retained) = ctx;
        let ((group, c, t), cmds, copies) = run;
        let sync = call.policy.per_group_sync;
        let copies = if sync { &mut copies[3..] } else { &mut copies[..] };
        let tokens = &call.tokens[c..c + t];
        if let Err(primary) = self.enqueue_group(t, group, sync, retained, ring, cmds, copies, tokens, call.cell0 + c) {
            let drained = self.drain_graphs(rows, workspace);
            return combine(Err(primary), drained);
        }
        cmds.clear();
        if sync {
            self.drain_graphs(rows, workspace)?;
        }
        Ok(())
    }
    /// Drains the last graphs, reads the encoded pages back and publishes the completed range.
    #[allow(clippy::too_many_arguments)]
    fn complete(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        call: &ScalarCall<'_>,
        pages: (Vec<Rc<Page>>, Vec<[Vec<u8>; 4]>),
        range: (usize, usize, usize, u64),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        let ((pages, mut changed), (first_page, first, end, generation)) = (pages, range);
        if !call.policy.per_group_sync {
            self.drain_graphs(rows, workspace)?;
        }
        if cancelled() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        for (p, runs) in changed.iter_mut().enumerate() {
            ring.read_encoded_page(first_page + p, runs)?;
        }
        Ok(OriginalMtpPrefill::finish(ring, pages, changed, (first, end, generation)))
    }
}
