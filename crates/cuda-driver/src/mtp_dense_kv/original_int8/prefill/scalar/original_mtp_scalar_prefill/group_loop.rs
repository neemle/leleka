//! The group loop of `OriginalMtpScalarPrefill::record_impl` (STRA-338): the page and record staging, the per-group
//! graph capture and enqueue, and the publication of the completed range.

use super::super::graph::GroupSubmission;
use super::{
    BufferHandle, Cap, DraftKvOutcome, Error, GroupSpan, MtpOriginalInt8, NativeBatchWorkspace, OriginalGraphKey,
    OriginalMtpPrefill, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPrefill, OriginalPromptRows,
    PagePublication, Rc, RecordRun, Result, ScalarCall, ScalarCommand, ScalarGroupSources, ScalarOperands, combine,
    zero_bytes,
};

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
    pub(in super::super) fn record_groups(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        at: (&ScalarCall<'_>, usize),
        operands: ScalarOperands<'_, 'ctx>,
    ) -> Result<DraftKvOutcome> {
        let (call, first_group) = at;
        let generation = run.ring.generation.checked_add(1).ok_or(Error::InvalidQwenShape)?;
        let (first, end) = (call.cell0 + first_group, call.cell0 + call.tokens.len());
        let first_page = first / 4;
        let (pages, changed) = OriginalMtpPrefill::prepare_pages(call.prior, end, first_page)?;
        // Literal prefill records [tokens n][steps4*n][positions24*n], one upload.
        let (records, rec) = self.build_records(call)?;
        let mut staging = vec![(records, rec)];
        let mut cmds = Vec::new();
        cmds.try_reserve(128).map_err(|_| Error::HostAllocation)?;
        if (run.cancelled)() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        self.restore_and_upload(run.workspace, run.ring, call, &mut staging)?;
        let sources = ScalarGroupSources { call, operands, records };
        if let Some(outcome) = self.run_groups(rows, run, &sources, &mut cmds)? {
            return Ok(outcome);
        }
        self.complete(rows, run, call, PagePublication { pages, changed, first_page, first, end, generation })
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
    /// Stages, cancellation-checks and submits every group of the prompt that the ring does not hold yet.
    fn run_groups(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        sources: &ScalarGroupSources<'_, 'ctx>,
        commands: &mut Vec<ScalarCommand>,
    ) -> Result<Option<DraftKvOutcome>> {
        let call = sources.call;
        let n = call.tokens.len();
        for (index, first_row) in (0..n).step_by(self.max_t).enumerate() {
            let row_count = self.max_t.min(n - first_row);
            if call.cell0 + first_row + row_count <= call.first_needed {
                continue;
            }
            let span = GroupSpan { index, first_row, row_count };
            let mut copies = self.stage_group(sources, run.ring, span, &mut *commands)?;
            if (run.cancelled)() {
                self.drain_graphs(rows, run.workspace)?;
                return Ok(Some(DraftKvOutcome::Cancelled));
            }
            let submission = Self::submission(call, span, &mut *commands, &mut copies);
            self.submit_group(rows, run, sources.operands.retained, submission)?;
        }
        Ok(None)
    }
    /// The scratch addresses and staging copies of one group, and its captured commands when no graph is cached.
    fn stage_group(
        &mut self,
        sources: &ScalarGroupSources<'_, 'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        span: GroupSpan,
        commands: &mut Vec<ScalarCommand>,
    ) -> Result<[ScalarCommand; 4]> {
        let ScalarGroupSources { call, operands, records } = *sources;
        let ScalarOperands { staged, embedding, .. } = operands;
        let io = self.group_io(span.row_count)?;
        let at = (call.tokens.len(), span.first_row, span.row_count);
        let copies = Self::group_copies(&io, records, (staged.rh, staged.rbytes), at)?;
        if self.needs_capture(span.row_count, call.policy.per_group_sync)? {
            let wh = &staged.wh;
            let cap = Cap { io, wh, eh: staged.eh, t: span.row_count, policy: call.policy, ring, embedding };
            self.capture_group(commands, &cap)?;
        }
        Ok(copies)
    }
    /// The rows, cells and commands of one group; a mapped-input group needs only the residual copy.
    fn submission<'a>(
        call: &'a ScalarCall<'_>,
        span: GroupSpan,
        kernels: &'a mut Vec<ScalarCommand>,
        copies: &'a mut [ScalarCommand; 4],
    ) -> GroupSubmission<'a> {
        let has_mapped_inputs = call.policy.per_group_sync;
        let copies = if has_mapped_inputs { &mut copies[3..] } else { &mut copies[..] };
        let tokens = &call.tokens[span.first_row..span.first_row + span.row_count];
        let first_cell = call.cell0 + span.first_row;
        GroupSubmission { index: span.index, tokens, first_cell, has_mapped_inputs, kernels, copies }
    }
    fn needs_capture(&mut self, t: usize, per_group_sync: bool) -> Result<bool> {
        let key = OriginalGraphKey::MtpPrefill { rows: t as u8, device_inputs: !per_group_sync };
        Ok(self.graphs.as_mut().ok_or(Error::ContextPoisoned)?.find_mut(key)?.is_none())
    }
    fn submit_group(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        retained: &Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        mut submission: GroupSubmission<'_>,
    ) -> Result<()> {
        if let Err(primary) = self.enqueue_group(&mut submission, retained, run.ring) {
            let drained = self.drain_graphs(rows, run.workspace);
            return combine(Err(primary), drained);
        }
        submission.kernels.clear();
        if submission.has_mapped_inputs {
            self.drain_graphs(rows, run.workspace)?;
        }
        Ok(())
    }
    /// Drains the last graphs, reads the encoded pages back and publishes the completed range.
    fn complete(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        call: &ScalarCall<'_>,
        publication: PagePublication,
    ) -> Result<DraftKvOutcome> {
        let PagePublication { pages, mut changed, first_page, first, end, generation } = publication;
        if !call.policy.per_group_sync {
            self.drain_graphs(rows, run.workspace)?;
        }
        if (run.cancelled)() {
            return Ok(DraftKvOutcome::Cancelled);
        }
        for (p, runs) in changed.iter_mut().enumerate() {
            run.ring.read_encoded_page(first_page + p, runs)?;
        }
        Ok(OriginalMtpPrefill::finish(run.ring, pages, changed, (first, end, generation)))
    }
}
