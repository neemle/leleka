//! Round and chain-step preparation of the MTP draft program (prepare_round, prepare_step, prepare_chain_step): the
//! before/after command lists, the selection kernel launch, staged-source validation and the graph-resource impl.

use super::super::mtp_original_check_batch_program::merge_prefix;
use super::{
    Context, Error, F, FullCommand, FullOwned, LaunchShape, MtpOriginalInt8, OriginalGraphResources,
    OriginalMtpDraftProgram, OriginalMtpForwardProgram, OriginalMtpFullForward, OriginalMtpFullPolicy,
    OriginalMtpScalarPrefill, PrefixRows, Result, ScalarCommand, ScalarPrefixPlan, SelectionReadback, SelectionSource,
    SelectionTarget, StagedSource, post_select, push,
};
use crate::DraftShape;

impl StagedSource<'_> {
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        self.window.validate_context(c)?;
        self.window.validate_selection(&self.selection)?;
        if self.rows == 0
            || self.rows > 8
            || self.accepted_row >= self.rows
            || if self.first_repeat {
                self.window.rows() != 1 || self.accepted_row != 0
            } else {
                self.rows != self.window.rows()
            }
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
impl FullOwned<'_> {
    pub(super) fn mapped_window_offset(&self) -> usize {
        let records = self.max_t * 236 + 384 + if self.coupled { 64 + 4096 * 4 } else { 0 };
        (records + 255) & !255
    }
    pub(super) fn validate_staged(&self, j: usize) -> Result<()> {
        self.validate(self.context)?;
        let source = self.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let source = source.as_ref().ok_or(Error::InvalidQwenShape)?;
        source.validate(self.context)?;
        if !source.ready || source.next_j != j {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// As `validate_staged` for a step of a run enqueued back to back: later steps may already be staged.
    pub(super) fn validate_staged_ahead(&self, j: usize) -> Result<()> {
        self.validate(self.context)?;
        let source = self.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let source = source.as_ref().ok_or(Error::InvalidQwenShape)?;
        source.validate(self.context)?;
        if !source.ready || source.next_j < j {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
impl crate::original_gpu_schedule::resources::Sealed for OriginalMtpDraftProgram<'_> {}
impl OriginalGraphResources for OriginalMtpDraftProgram<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.program.validate_context(c)
    }
    fn validate_replay_context(&self, c: &Context<'_>) -> Result<()> {
        self.program.validate_context(c)?;
        self.program.tail.validate_staged(self.j)?;
        if self.j == 0
            && self
                .program
                .tail
                .source
                .try_borrow()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_ref()
                .is_none_or(|s| s.rows != self.rows)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}
impl<'ctx> OriginalMtpFullForward<'ctx> {
    pub fn planned_pinned_host_bytes(shape: &DraftShape, max_t: usize, coupled: bool) -> Result<usize> {
        if !(1..=8).contains(&max_t) {
            return Err(Error::InvalidQwenShape);
        }
        let records = max_t * 236 + 384 + if coupled { 64 + 4096 * 4 } else { 0 };
        Ok(((records + 255) & !255) + max_t * shape.hc_width() * 4)
    }
    /// Capture is prepared before mapped input writes, as in Original. Only real
    /// stage_verify_window completion can subsequently authorize replay.
    pub fn prepare_round(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        rows: usize,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        self.check_round_rows(scalar, rows, policy)?;
        let catchup = self.prefix_commands(scalar, ring, policy, PrefixRows { rows, step_row: 0 })?;
        let ra = 2 * self.inner.max_t - 1;
        let prefix = self.round_prefix(scalar, ring, policy, ra)?;
        let mut program = self.program(scalar, ring, prefix, policy)?;
        let catchup_commands = Self::catchup_commands(&program, catchup.commands)?;
        let coupled_stage = program.coupled_stage.take();
        let before = self.round_before(scalar, rows)?;
        let after = self.round_after(scalar, rows, ra)?;
        let post = post_select(&program, 0)?;
        Ok(OriginalMtpDraftProgram {
            program,
            rows,
            j: 0,
            before,
            after,
            post,
            catchup: catchup_commands,
            catchup_embed: catchup.native_embedding,
            coupled_stage,
            direct_window: None,
        })
    }
    /// The catch-up commands, with their adjacent checks batched when the program's are.
    fn catchup_commands(
        program: &OriginalMtpForwardProgram<'ctx>,
        commands: Vec<ScalarCommand>,
    ) -> Result<Vec<ScalarCommand>> {
        if program.check_batch.is_some() { merge_prefix(commands) } else { Ok(commands) }
    }
    fn check_round_rows(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        rows: usize,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        if rows == 0
            || rows > self.inner.max_t
            || scalar.max_t != self.inner.max_t
            || policy.coupled_j.is_some_and(|j| j != 0)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// The one-row prefix at row `ra` without its leading reset.
    fn round_prefix(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        ra: usize,
    ) -> Result<ScalarPrefixPlan<'ctx>> {
        let mut plan = self.prefix_commands(scalar, ring, policy, PrefixRows { rows: 1, step_row: ra })?;
        // One reset before catch-up; later flags OR into the same full-stage safety
        // owner until the final actual drain. Never erase an earlier numerical fault.
        if !matches!(plan.commands.first(), Some(ScalarCommand::Kernel { asset: 0, index: 11, .. })) {
            return Err(Error::InvalidQwenShape);
        }
        plan.commands.remove(0);
        Ok(plan)
    }
    /// Mapped-input copies that run before the capture: ids, records, indices and the residual window.
    fn round_before(&self, scalar: &OriginalMtpScalarPrefill<'ctx>, rows: usize) -> Result<Vec<FullCommand>> {
        let mut before = Vec::new();
        let o = &self.inner;
        mapped_i32(&mut before, scalar.address(12, rows * 4)?, o.mapped_address(0, rows * 4)?, rows)?;
        self.push_round_tables(&mut before, rows)?;
        let row_bytes = self.residual_row_bytes();
        let n4 = rows * row_bytes / 16;
        push(
            &mut before,
            10,
            1,
            LaunchShape::new([n4.div_ceil(256).min(64) as u32, 1, 1], [256, 1, 1], 0),
            vec![
                F::U64(scalar.address(0, rows * row_bytes)?),
                F::U64(o.mapped_address(o.mapped_window_offset(), rows * row_bytes)?),
                F::I64(n4 as i64),
            ],
        )?;
        Ok(before)
    }
    fn push_round_tables(&self, before: &mut Vec<FullCommand>, rows: usize) -> Result<()> {
        let o = &self.inner;
        mapped_i32(before, o.address(31)?, o.mapped_address(self.inner.max_t * 4 + 64, rows * 32)?, rows * 8)?;
        mapped_i32(before, o.address(32)?, o.mapped_address(self.inner.max_t * 36 + 128, rows * 192)?, rows * 48)?;
        mapped_i32(before, o.address(33)?, o.mapped_address(self.inner.max_t * 228 + 192, 8)?, 2)
    }
    /// Selection and late full-step records execute AFTER real catch-up kernels.
    fn round_after(&self, scalar: &OriginalMtpScalarPrefill<'ctx>, rows: usize, ra: usize) -> Result<Vec<FullCommand>> {
        let mut after = Vec::new();
        let o = &self.inner;
        let row_bytes = self.residual_row_bytes();
        let source = SelectionSource {
            residual_rows: scalar.address(0, rows * row_bytes)?,
            row_values: row_bytes / 4,
            token_ids: scalar.address(12, rows * 4)?,
            row_index: o.address(33)?,
        };
        let target = SelectionTarget { residual: scalar.address(0, row_bytes)?, token: scalar.address(12, 4)? };
        mtp_select(
            &mut after,
            source,
            target,
            SelectionReadback { mapped_token: 0, step: 0, probability: 0, mapped_probability: 0 },
        )?;
        self.push_row_records(&mut after, ra)?;
        Ok(after)
    }
    /// The step-record and index-record copies of `row`.
    fn push_row_records(&self, v: &mut Vec<FullCommand>, row: usize) -> Result<()> {
        let o = &self.inner;
        mapped_i32(
            v,
            o.address(31)? + (row * 16) as u64,
            o.mapped_address(self.inner.max_t * 4 + 64 + row * 16, 16)?,
            4,
        )?;
        mapped_i32(
            v,
            o.address(32)? + (row * 96) as u64,
            o.mapped_address(self.inner.max_t * 36 + 128 + row * 96, 96)?,
            24,
        )
    }
    fn check_step_index(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        j: usize,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        if j == 0
            || j >= self.inner.max_t - 1
            || scalar.max_t != self.inner.max_t
            || policy.coupled_j.is_some_and(|v| v as usize != j)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub fn prepare_step(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        j: usize,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        self.step_program(scalar, ring, (j, false), policy)
    }

    /// The chain step `j` for a run of steps enqueued back to back (`LELEKA_DRAFT_CHAIN_PIPELINE`): the same
    /// kernels as `prepare_step` without the two flag resets (tail flags, prefix status words), so a fault of any
    /// step stays set until the host reads the words once after the last step.
    pub fn prepare_chain_step(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        j: usize,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        self.step_program(scalar, ring, (j, true), policy)
    }

    fn step_program(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        (j, accumulate): (usize, bool),
        policy: &OriginalMtpFullPolicy,
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        self.check_step_index(scalar, j, policy)?;
        let row = self.inner.max_t + j - 1;
        let prefix = self.prefix_commands(scalar, ring, policy, PrefixRows { rows: 1, step_row: row })?;
        let mut program = self.program(scalar, ring, prefix, policy)?;
        if accumulate {
            program.accumulate_flags()?;
        }
        self.step_draft(program, (row, j))
    }

    fn step_draft(
        &self,
        program: OriginalMtpForwardProgram<'ctx>,
        (row, j): (usize, usize),
    ) -> Result<OriginalMtpDraftProgram<'ctx>> {
        let mut before = Vec::new();
        self.push_row_records(&mut before, row)?;
        let post = post_select(&program, j)?;
        Ok(OriginalMtpDraftProgram {
            program,
            rows: 1,
            j,
            before,
            after: Vec::new(),
            post,
            catchup: Vec::new(),
            catchup_embed: None,
            coupled_stage: None,
            direct_window: None,
        })
    }
}
pub(super) fn mapped_i32(v: &mut Vec<FullCommand>, dst: u64, src: u64, n: usize) -> Result<()> {
    push(v, 10, 2, LaunchShape::new([1, 1, 1], [128, 1, 1], 0), vec![F::U64(dst), F::U64(src), F::I32(n as i32)])
}
/// Appends the selection kernel launch: it picks the row of `source` named by `row_index`, copies it to `target` and
/// records the draft token and probability of `readback`.
pub(super) fn mtp_select(
    v: &mut Vec<FullCommand>,
    source: SelectionSource,
    target: SelectionTarget,
    readback: SelectionReadback,
) -> Result<()> {
    let SelectionSource { residual_rows: r, row_values, token_ids: ids, row_index: row } = source;
    let SelectionTarget { residual: rin, token: tok } = target;
    let SelectionReadback { mapped_token: out, step: j, probability: prob, mapped_probability: outp } = readback;
    let head = [F::U64(r), F::I64(row_values as i64), F::U64(ids), F::U64(row), F::U64(rin)];
    let tail = [F::U64(tok), F::U64(out), F::I32(j as i32), F::U64(prob), F::U64(outp)];
    push(v, 12, 2, LaunchShape::new([16, 1, 1], [256, 1, 1], 0), head.into_iter().chain(tail).collect())
}
