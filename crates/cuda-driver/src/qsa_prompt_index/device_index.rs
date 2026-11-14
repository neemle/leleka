//! Private real-arena continuation of the exact old prompt program.
use super::run_phases::HostStaging;
use super::{
    ArenaRows, IndexProgramSpans, NativeBatchWorkspace, QsaIndexPrior, QsaPromptIndexState, QsaPromptIndexWorkspace,
    Result, ffi,
};
impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    /// Runs the prompt (non-decode) index program over device rows that are already in the arena.
    pub(super) fn run_original_arena(
        &mut self,
        prior: QsaIndexPrior<'_>,
        rows: ArenaRows,
        spans: IndexProgramSpans,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        let (t, p0, out) = (rows.row_count, rows.first_position, spans.outputs);
        let (n, p) = (t as usize, p0 as usize);
        self.upload_run_state(p, prior.pooled, prior.tail, prior.dead)?;
        let mut prepared = self.prepare_run((t, p0, false), Some((rows.raw_scores, rows.index_query)), out[0])?;
        self.push_run_commands(&mut prepared.commands, &prepared.plan, Some(rows.full_query), spans)?;
        let (mut host, plan) = HostStaging::new(prepared, None);
        self.execute_run(&plan, out, ws, &mut host)?;
        self.check_run_flags(&host.flags)?;
        self.check_selected_ids(out[3], p, n)
    }
    pub(super) fn final_state_original_arena(
        &mut self,
        p0: usize,
        t: usize,
        initial_tail: &[f32],
        raw_h: ffi::BufferHandle,
    ) -> Result<QsaPromptIndexState> {
        self.final_state_with(p0, t, initial_tail, Some(raw_h))
    }
}
