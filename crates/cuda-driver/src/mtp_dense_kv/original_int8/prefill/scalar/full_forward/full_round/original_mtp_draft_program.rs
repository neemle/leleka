//! Capture and per-round staging of OriginalMtpDraftProgram: replays the coupled stage, catch-up, forward program and
//! post commands into a graph, stages each round or chain step into the mapped records, and reads the step output back.

use super::super::mtp_original_check_batch_program::launch_prefix_command;
use super::{
    Error, FA, FullCommand, LaunchShape, MTP_ORIGINAL_MAX_CELLS, NativeHeadSelection, OriginalCapture,
    OriginalGraphResources, OriginalMtpDraftProgram, OriginalMtpNativeGather, OriginalMtpStepOutput,
    OriginalVerifyWindow, Rc, Result, SamplerParams, ScalarCommand, StagedSource, combine, full_mapped, overlap, put,
};

impl<'ctx> OriginalMtpDraftProgram<'ctx> {
    pub(super) fn enqueue_commands(&mut self, c: &mut OriginalCapture<'_, '_>, which: bool) -> Result<()> {
        let stream = c.stream_handle(self.program.context)?;
        let commands = if which { &mut self.before } else { &mut self.after };
        for command in commands {
            self.program.tail.modules[command.asset].launch(command.index, command.shape, stream, &mut command.args)?;
        }
        Ok(())
    }
    pub fn capture(&mut self, c: &mut OriginalCapture<'_, '_>) -> Result<()> {
        self.validate_context(self.program.context)?;
        c.validate_context(self.program.context)?;
        if let Some(window) = &self.direct_window {
            window.validate_context(self.program.context)?;
        }
        let stream = c.stream_handle(self.program.context)?;
        let result = self.capture_all(c, stream);
        if result.is_err() {
            self.program.tail.failed.set(true);
            self.program.context.poison();
            self.program.context.retain_driver();
        }
        result
    }

    /// The coupled stage, the commands before the catch-up, the catch-up, the commands after it, the forward
    /// program and the post commands, in capture order.
    fn capture_all(&mut self, c: &mut OriginalCapture<'_, '_>, stream: usize) -> Result<()> {
        if let Some(stage) = &mut self.coupled_stage {
            self.program.tail.modules[20].launch(1, LaunchShape::new([1, 1, 1], [256, 1, 1], 0), stream, stage)?;
        }
        self.enqueue_commands(c, true)?;
        self.capture_catchup(c, stream)?;
        self.enqueue_commands(c, false)?;
        self.program.capture(c)?;
        let p = &self.program;
        for command in &mut self.post {
            p.tail.modules[command.asset].launch(command.index, command.shape, stream, &mut command.args)?;
        }
        Ok(())
    }

    fn capture_catchup(&mut self, c: &mut OriginalCapture<'_, '_>, stream: usize) -> Result<()> {
        for (i, cmd) in self.catchup.iter_mut().enumerate() {
            if i == 1
                && let Some(e) = &mut self.catchup_embed
            {
                e.capture(c)?;
            }
            let (modules, batch) = (&self.program.owners.modules, self.program.check_batch.as_ref());
            launch_prefix_command(modules, batch, stream, cmd)?;
        }
        Ok(())
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        let mut n = self.program.metadata_bytes()?
            + std::mem::size_of::<Self>()
            + self.catchup_embed.as_ref().map_or(0, OriginalMtpNativeGather::metadata_bytes)
            + self.coupled_stage.as_ref().map_or(0, FA::metadata_bytes);
        for v in [&self.before, &self.after, &self.post] {
            n = n.checked_add(v.capacity() * std::mem::size_of::<FullCommand>()).ok_or(Error::BudgetExceeded)?;
            for c in v {
                n = n.checked_add(c.args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;
            }
        }
        n = n
            .checked_add(self.catchup.capacity() * std::mem::size_of::<ScalarCommand>())
            .ok_or(Error::BudgetExceeded)?;
        for c in &self.catchup {
            if let ScalarCommand::Kernel { args, .. } = c {
                n = n.checked_add(args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;
            }
        }
        Ok(n)
    }
    pub(crate) fn stage_sampling(&self, params: SamplerParams, history: &[i32; 4096]) -> Result<()> {
        self.program.stage_coupled_after_actual_retirement(params, history)
    }
    pub(crate) fn stage_round(
        &mut self,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        selection: NativeHeadSelection,
        a: usize,
        stream: usize,
    ) -> Result<()> {
        self.stage_round_admit(&window, &selection, a)?;
        let source = window.residuals()?;
        if let Some(captured) = &self.direct_window {
            // Original bind uses Verifier::final_R_all(), a real DEVICE span.
            if captured.retained_residual_address_for_mtp()? != source.qwen_address() {
                return Err(Error::InvalidQwenShape);
            }
            self.stage_round_install(Rc::clone(&window), selection, a)?;
            self.direct_window = Some(window);
            return self.write_mapped_round();
        }
        let dest = self.stage_round_dest(source.qwen_address())?;
        self.stage_round_install(window, selection, a)?;
        self.stage_round_dma(dest, source.qwen_address(), stream)?;
        self.write_mapped_round()
    }

    fn stage_round_admit(
        &self,
        window: &OriginalVerifyWindow<'ctx>,
        selection: &NativeHeadSelection,
        a: usize,
    ) -> Result<()> {
        self.validate_context(self.program.context)?;
        if self.j != 0 || self.rows != window.rows() || a >= self.rows {
            return Err(Error::InvalidQwenShape);
        }
        window.validate_context(self.program.context)?;
        window.validate_selection(selection)?;
        window.validate_mtp_geometry()?;
        let o = &self.program.tail;
        if selection.vocabulary() != o.weights.id_vocab
            || window.first_position().checked_add(self.rows.max(a + 1)).is_none_or(|n| n > MTP_ORIGINAL_MAX_CELLS)
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }

    /// The mapped window destination of the residual copy; both ends 16-byte aligned and disjoint.
    fn stage_round_dest(&self, source: u64) -> Result<u64> {
        let o = &self.program.tail;
        let bytes = self.rows * o.shape.hc_width() * 4;
        let dest = o.mapped_address(o.mapped_window_offset(), bytes)?;
        // Admission precedes every mutation. Prior source retained until actual drain.
        if !source.is_multiple_of(16) || dest % 16 != 0 || overlap(source, bytes, dest, bytes)? {
            return Err(Error::InvalidSize);
        }
        Ok(dest)
    }

    /// Replaces the staged source; the prior one stays retained until the actual drain.
    fn stage_round_install(
        &self,
        window: Rc<OriginalVerifyWindow<'ctx>>,
        selection: NativeHeadSelection,
        a: usize,
    ) -> Result<()> {
        let new = StagedSource {
            window,
            selection,
            accepted_row: a,
            next_j: 0,
            ready: false,
            rows: self.rows,
            first_repeat: false,
        };
        new.validate(self.program.context)?;
        *self.program.tail.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)? = Some(new);
        Ok(())
    }

    /// Copies the verifier residuals into the mapped window under one context guard.
    fn stage_round_dma(&self, dest: u64, source: u64, stream: usize) -> Result<()> {
        let o = &self.program.tail;
        let g = self.program.context.enter().inspect_err(|_| {
            o.failed.set(true);
            self.program.context.poison();
            self.program.context.retain_driver();
        })?;
        let op = o.modules[13].copy(dest, source, self.rows * o.shape.hc_width() * 4, stream);
        let pop = g.finish();
        if op.is_err() || pop.is_err() {
            o.failed.set(true);
            self.program.context.poison();
            self.program.context.retain_driver();
        }
        combine(op, pop)
    }
    pub(super) fn write_mapped_round(&self) -> Result<()> {
        let o = &self.program.tail;
        let b = o.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let actual = b.as_ref().ok_or(Error::InvalidQwenShape)?;
        actual.validate(self.program.context)?;
        if actual.rows != self.rows {
            return Err(Error::InvalidQwenShape);
        }
        let mut borrow = o.mapped.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let mapped = borrow.as_mut().ok_or(Error::ContextPoisoned)?;
        Self::write_round_ids(mapped, o.max_t, actual)?;
        Self::write_round_accepted(mapped, o.max_t, actual)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// The accepted row's cell position and index, and the cleared status word.
    fn write_round_accepted(
        mapped: &mut full_mapped::MappedOwner,
        max_t: usize,
        actual: &StagedSource<'ctx>,
    ) -> Result<()> {
        put(mapped, max_t, 2 * max_t - 1, actual.window.first_position() + actual.accepted_row)?;
        mapped.write(max_t * 228 + 192, &(actual.accepted_row as i32).to_le_bytes())?;
        mapped.write(max_t * 228 + 196, &0i32.to_le_bytes())
    }

    /// The selected token id and the cell position of every row.
    fn write_round_ids(mapped: &mut full_mapped::MappedOwner, max_t: usize, actual: &StagedSource<'ctx>) -> Result<()> {
        for i in 0..actual.rows {
            let id = actual.selection.ids()[if actual.first_repeat { 0 } else { i }];
            mapped.write(i * 4, &id.to_le_bytes())?;
            put(mapped, max_t, i, actual.window.first_position() + i)?;
        }
        Ok(())
    }
    pub(crate) fn stage_first_after_capture(&self) -> Result<()> {
        self.program.tail.validate_staged(0)?;
        let b = self.program.tail.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        if b.as_ref().is_none_or(|s| !s.first_repeat || s.rows != self.rows) {
            return Err(Error::InvalidQwenShape);
        }
        drop(b);
        self.write_mapped_round()
    }

    pub(crate) fn stage_completed(&self) -> Result<()> {
        let mut b = self.program.tail.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let s = b.as_mut().ok_or(Error::InvalidQwenShape)?;
        s.validate(self.program.context)?;
        s.ready = true;
        Ok(())
    }
    pub(crate) fn stage_chain(&self) -> Result<()> {
        self.program.tail.validate_staged(self.j)?;
        let source = self.program.tail.source.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let s = source.as_ref().ok_or(Error::InvalidQwenShape)?;
        let cell = s
            .window
            .first_position()
            .checked_add(s.accepted_row)
            .and_then(|n| n.checked_add(self.j))
            .ok_or(Error::InvalidQwenShape)?;
        let mut b = self.program.tail.mapped.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        put(
            b.as_mut().ok_or(Error::ContextPoisoned)?,
            self.program.tail.max_t,
            self.program.tail.max_t + self.j - 1,
            cell,
        )?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// Stages the cell record of chain step `j` while step `j - 1` is still in flight on the same stream (a run of
    /// steps enqueued back to back): the sequential path moves `next_j` on only after reading the previous step's
    /// output, here stream order guarantees the previous step finishes first, so the position is advanced now.
    pub(crate) fn stage_chain_ahead(&self) -> Result<()> {
        if self.j == 0 {
            return Err(Error::InvalidQwenShape);
        }
        {
            let mut source = self.program.tail.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
            let s = source.as_mut().ok_or(Error::InvalidQwenShape)?;
            if s.next_j + 1 != self.j && s.next_j != self.j {
                return Err(Error::InvalidQwenShape);
            }
            s.next_j = self.j;
        }
        self.stage_chain()
    }

    pub(crate) fn finish_after_drain(&self) -> Result<OriginalMtpStepOutput> {
        self.program.tail.validate_staged(self.j)?;
        self.finish_after_drain_flags(true)
    }

    /// The step's output after the stream drained; `check_flags` reads the numerical flag words too (the steps of a
    /// run enqueued back to back share them, so only the last step's read covers the whole run).
    pub(crate) fn finish_after_drain_flags(&self, check_flags: bool) -> Result<OriginalMtpStepOutput> {
        self.program.tail.validate_staged_ahead(self.j)?;
        if check_flags {
            self.program.validate_flags_after_actual_drain()?;
        }
        let (token, probability) = self.read_step_output()?;
        let mut b = self.program.tail.source.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let s = b.as_mut().ok_or(Error::InvalidQwenShape)?;
        s.validate(self.program.context)?;
        s.next_j = s.next_j.max(self.j + 1);
        Ok(OriginalMtpStepOutput { token, probability })
    }

    /// The step's token and probability from the mapped records, checked to be a valid token and probability.
    fn read_step_output(&self) -> Result<(i32, f32)> {
        let o = &self.program.tail;
        let b = o.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let m = b.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut id = [0; 4];
        let mut probability = [0; 4];
        m.read(o.max_t * 228 + 256 + self.j * 4, &mut id)?;
        m.read(o.max_t * 232 + 320 + self.j * 4, &mut probability)?;
        let token = i32::from_le_bytes(id);
        let probability = f32::from_le_bytes(probability);
        if token < 0
            || token as usize >= o.weights.id_vocab
            || !probability.is_finite()
            || !(0.0..=1.0).contains(&probability)
        {
            return Err(Error::InvalidQ8Activation);
        }
        Ok((token, probability))
    }
}
