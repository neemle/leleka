//! Capture and post-drain checks of OriginalMtpForwardProgram: replays the prefix, coupled stage, flag reset and tail
//! commands into a graph, then validates the status flags, reads the step output and stages coupled sampler state.

use super::mtp_original_check_batch_program::{
    CheckBatchModules, is_tail_batch, launch_prefix_command, launch_tail_batch,
};
use super::{
    Error, FA, FullCommand, FullOwned, MtpOriginalRingResources, OriginalCapture, OriginalGraphResources,
    OriginalMtpForwardProgram, OriginalMtpNativeGather, OriginalMtpStepOutput, Result, SamplerParams, ScalarCommand,
    TAIL_FLAGS, abi, combine, full_abi, symbols,
};
use abi::LaunchShape;

impl OriginalMtpForwardProgram<'_> {
    /// The only public execution surface is the real typed capture token. Input,
    /// weights, ring, actual statuses and every stable argument remain in `self`.
    pub fn capture(&mut self, capture: &mut OriginalCapture<'_, '_>) -> Result<()> {
        self.validate_context(self.context)?;
        capture.validate_context(self.context)?;
        let stream = capture.stream_handle(self.context)?;
        self.capture_prefix(capture, stream)?;
        // These fixed device transports exactly occupy Original's Q split and
        // window_ids positions in record_forward, before attention launch.
        for command in self.tail_commands.iter_mut() {
            Self::launch_tail_command(
                (&self.tail, &self.ring),
                (&self.args.split, &mut self.args.window),
                stream,
                (self.check_batch.as_ref(), command),
            )?;
        }
        Ok(())
    }

    /// The coupled sampler stage, the tail flag reset and the scalar prefix commands (the native embedding is
    /// captured before the second one).
    fn capture_prefix(&mut self, capture: &mut OriginalCapture<'_, '_>, stream: usize) -> Result<()> {
        self.capture_coupled_stage(stream)?;
        self.capture_flag_reset(stream)?;
        for (i, command) in self.prefix.iter_mut().enumerate() {
            if i == 1
                && let Some(e) = &mut self.native_embedding
            {
                e.capture(capture)?;
            }
            if !(i == 0 && self.accumulate_flags) {
                launch_prefix_command(&self.owners.modules, self.check_batch.as_ref(), stream, command)?;
            }
        }
        Ok(())
    }

    fn capture_coupled_stage(&mut self, stream: usize) -> Result<()> {
        match &mut self.coupled_stage {
            Some(stage) => self.tail.modules[20].launch(1, LaunchShape::new([1, 1, 1], [256, 1, 1], 0), stream, stage),
            None => Ok(()),
        }
    }

    /// The tail flag reset, unless this program accumulates its flags with the steps around it.
    fn capture_flag_reset(&mut self, stream: usize) -> Result<()> {
        if self.accumulate_flags {
            return Ok(());
        }
        let shape = LaunchShape::new([1, 1, 1], [256, 1, 1], 0);
        self.owners.modules[0].launch(11, shape, stream, &mut self.args.reset)
    }

    /// One tail command, preceded by the Q split copy or the window-ids transport where Original puts them.
    fn launch_tail_command(
        (tail, ring): (&FullOwned<'_>, &MtpOriginalRingResources<'_>),
        (split, window): (&full_abi::Copy2D, &mut abi::Arguments),
        stream: usize,
        (batch, command): (Option<&CheckBatchModules>, &mut FullCommand),
    ) -> Result<()> {
        if is_tail_batch(command) {
            return launch_tail_batch(batch, stream, command);
        }
        if command.asset == 16 && command.index == 0 {
            tail.modules[13].copy2d(split, stream)?;
        }
        if (command.asset == 19 || command.asset == symbols::DAILY_ASSET) && command.index == 0 {
            let shape = LaunchShape::new([8, 1, 1], [256, 1, 1], 0);
            ring.physical.modules[1].as_ref().ok_or(Error::ContextPoisoned)?.launch(2, shape, stream, window)?;
        }
        tail.modules[command.asset].launch(command.index, command.shape, stream, &mut command.args)
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        let mut n = self.args.window.metadata_bytes()
            + self.args.reset.metadata_bytes()
            + self.native_embedding.as_ref().map_or(0, OriginalMtpNativeGather::metadata_bytes)
            + self.coupled_stage.as_ref().map_or(0, FA::metadata_bytes)
            + std::mem::size_of::<Self>()
            + self.prefix.capacity() * std::mem::size_of::<ScalarCommand>()
            + self.tail_commands.capacity() * std::mem::size_of::<FullCommand>()
            + std::mem::size_of::<full_abi::Copy2D>();
        for command in &self.prefix {
            if let ScalarCommand::Kernel { args, .. } = command {
                n = n.checked_add(args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;
            }
        }
        for command in &self.tail_commands {
            n = n.checked_add(command.args.metadata_bytes()).ok_or(Error::BudgetExceeded)?;
        }
        Ok(n)
    }
}
impl OriginalMtpForwardProgram<'_> {
    /// Capture this program without the tail flag reset and without the prefix plan's leading status reset (the plan
    /// keeps the command: the native embedding is captured by command index).
    pub(crate) fn accumulate_flags(&mut self) -> Result<()> {
        if !matches!(self.prefix.first(), Some(ScalarCommand::Kernel { asset: 0, index: 11, .. })) {
            return Err(Error::InvalidQwenShape);
        }
        self.accumulate_flags = true;
        Ok(())
    }

    pub(crate) fn validate_flags_after_actual_drain(&self) -> Result<()> {
        self.validate_context(self.context)?;
        let h = self.tail.handle(27)?;
        let mut prefix = [0u8; 64];
        let mut flags = [0u8; TAIL_FLAGS * 4];
        let g = self.context.enter().inspect_err(|_| {
            self.tail.failed.set(true);
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copies = self.copy_flags(h, &mut prefix, &mut flags);
        let pop = g.finish();
        if copies.is_err() || pop.is_err() {
            self.tail.failed.set(true);
            self.context.poison();
            self.context.retain_driver();
        }
        combine(copies, pop)?;
        if prefix
            .chunks_exact(4)
            .chain(flags.chunks_exact(4))
            .any(|b| u32::from_le_bytes(b.try_into().expect("whole flag")) != 0)
        {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }

    /// Reads the prefix status words and the tail flags back.
    fn copy_flags(&self, h: crate::ffi::BufferHandle, prefix: &mut [u8; 64], flags: &mut [u8]) -> Result<()> {
        let status = self.owners.status.handle.ok_or(Error::ContextPoisoned)?;
        self.context.driver.api.copy_to(status.checked_subspan(self.owners.status.bytes, 0, 64)?, prefix)?;
        self.context.driver.api.copy_to(h, flags)
    }
    pub(crate) fn output_after_actual_drain(&self) -> Result<OriginalMtpStepOutput> {
        self.validate_flags_after_actual_drain()?;
        let mapped_borrow = self.tail.mapped.try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let mapped = mapped_borrow.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut id = [0u8; 4];
        let mut probability = [0u8; 4];
        mapped.read(self.tail.max_t * 228 + 256, &mut id)?;
        mapped.read(self.tail.max_t * 232 + 320, &mut probability)?;
        let token = i32::from_le_bytes(id);
        let probability = f32::from_le_bytes(probability);
        if token < 0
            || token as usize >= self.tail.weights.id_vocab
            || !probability.is_finite()
            || !(0.0..=1.0).contains(&probability)
        {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(OriginalMtpStepOutput { token, probability })
    }
}

impl OriginalMtpForwardProgram<'_> {
    pub(crate) fn stage_coupled_after_actual_retirement(
        &self,
        params: SamplerParams,
        history: &[i32; 4096],
    ) -> Result<()> {
        self.validate_context(self.context)?;
        params.validate()?;
        if !self.tail.coupled {
            return Err(Error::InvalidQwenShape);
        }
        if history.iter().any(|id| *id < -1 || *id >= 0 && *id as usize >= self.tail.weights.id_vocab) {
            return Err(Error::InvalidQwenShape);
        }
        self.write_coupled(&params.bytes(), &history_bytes(history))
    }

    fn write_coupled(&self, params: &[u8], history: &[u8; 4096 * 4]) -> Result<()> {
        let mut borrow = self.tail.mapped.try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let mapped = borrow.as_mut().ok_or(Error::ContextPoisoned)?;
        let base = self.tail.max_t * 236 + 384;
        mapped.write(base, params)?;
        mapped.write(base + 64, history)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// The history ids as little-endian words.
fn history_bytes(history: &[i32; 4096]) -> [u8; 4096 * 4] {
    let mut bytes = [0u8; 4096 * 4];
    for (i, id) in history.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
    }
    bytes
}
