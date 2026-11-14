//! Methods of `MmqWorkspace`: `finish_finite`, `finite`, `quantize`, `quantize_with_operator` and 15 more.
//! Functions: `finite_extent`, `finite_verdict`, `finite_output_name`. Defines `StreamKLaunch`, `ProjectPlan`.

use super::{
    DOWN, Error, GATE, GROUP, HIDDEN, Layout, MmqChunkActivation, MmqExperiment, MmqFormat, MmqProfile, MmqWeights,
    MmqWorkspace, ProjectionSlots, QueuedCommand, Result, SCRATCH, STATUS, UP, commands, ffi, native_activation,
    native_integer,
};

impl<'ctx> MmqWorkspace<'ctx> {
    pub(in super::super) fn finish_finite(
        &self,
        mut commands: Vec<QueuedCommand>,
        index: usize,
        amount: usize,
        q8: bool,
    ) -> Result<()> {
        let (bytes, tail) = finite_extent(amount, q8)?;
        let source = self.handle(index, bytes, 4)?;
        let status = self.handle(STATUS, 4, 4)?;
        if source.overlaps(self.buffer(index)?.bytes, status, 4) {
            return Err(Error::OutputAliasesInput);
        }
        // All validation and owner construction precede the first launch.
        if commands.len() > 3 {
            return Err(Error::InvalidProjectionShape);
        }
        commands.push(self.zero_command(STATUS, 4)?);
        commands.push(QueuedCommand::Helper(
            self.kernel(1)?,
            (bytes / 4) as u32,
            ffi::MmqResidentArguments::finite(source, status, u32::from(q8), amount as u32, tail as u32),
        ));
        finite_verdict(self.run_queued(commands, Some(status))?, index, q8)
    }
    #[cfg(test)]
    pub(in super::super) fn finite(&self, index: usize, amount: usize, q8: bool) -> Result<()> {
        self.finish_finite(commands()?, index, amount, q8)
    }
    pub(in super::super) fn quantize(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
        self.quantize_with_operator(input, packed, l, false)
    }
    pub(in super::super) fn quantize_with_operator(
        &self,
        input: usize,
        packed: usize,
        l: Layout,
        original: bool,
    ) -> Result<()> {
        if !original && self.native_activation.is_some() {
            return self.quantize_native(input, packed, l);
        }
        let (ih, qh) = self.quantize_handles(input, packed, l)?;
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        e.check()?;
        let mut commands = commands()?;
        commands.push(self.zero_command(packed, l.packed)?);
        commands.push(QueuedCommand::Quantize(
            e.quantizer.ok_or(Error::ContextPoisoned)?,
            l,
            ffi::MmqQuantArguments::new(ih, qh, l),
        ));
        self.finish_finite(commands, packed, l.payload / 144, true)
    }
    fn quantize_handles(
        &self,
        input: usize,
        packed: usize,
        l: Layout,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let ih = self.handle(input, l.input, 16)?;
        let qh = self.handle(packed, l.packed, 16)?;
        if ih.overlaps(self.buffer(input)?.bytes, qh, self.buffer(packed)?.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((ih, qh))
    }

    pub(in super::super) fn quantize_native(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
        self.check()?;
        let (ih, qh, sh) = self.quantize_native_handles(input, packed, l)?;
        let n = self.native_activation.as_ref().ok_or(Error::InvalidProjectionShape)?;
        self.check_native_alias(n)?;
        let cmds = self.native_quantize_commands(n, [ih, qh, sh], l)?;
        match self.run_queued(cmds, Some(sh))? {
            0 => Ok(()),
            _ => Err(Error::InvalidQ8Activation),
        }
    }
    fn native_quantize_commands(
        &self,
        n: &native_activation::NativeActivation<'ctx>,
        [ih, qh, sh]: [ffi::BufferHandle; 3],
        l: Layout,
    ) -> Result<Vec<QueuedCommand>> {
        let mut cmds = commands()?;
        cmds.push(self.zero_command(STATUS, 4)?);
        n.append(&mut cmds, [ih, qh, sh], l)?;
        // Preserve native status bits: never zero between native quantize and proof.
        cmds.push(QueuedCommand::Helper(
            self.kernel(1)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::finite(qh, sh, 1, (l.payload / 144) as u32, 9216),
        ));
        Ok(cmds)
    }
    fn quantize_native_handles(
        &self,
        input: usize,
        packed: usize,
        l: Layout,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle, ffi::BufferHandle)> {
        let ih = self.handle(input, l.input, 16)?;
        let qh = self.handle(packed, l.packed, 16)?;
        let sh = self.handle(STATUS, 4, 4)?;
        let sources = [(ih, self.buffer(input)?.bytes), (qh, self.buffer(packed)?.bytes), (sh, 4)];
        for i in 0..sources.len() {
            for j in i + 1..sources.len() {
                if sources[i].0.overlaps(sources[i].1, sources[j].0, sources[j].1) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok((ih, qh, sh))
    }
    fn check_native_alias(&self, n: &native_activation::NativeActivation<'ctx>) -> Result<()> {
        let nh = n.buffer()?.handle.ok_or(Error::ContextPoisoned)?;
        for b in self.buffers.iter().flatten() {
            if nh.overlaps(native_activation::CHARGE, b.handle.ok_or(Error::ContextPoisoned)?, b.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }

    pub(in super::super) fn project(
        &self,
        weights: &MmqWeights<'_>,
        packed: usize,
        out: usize,
        tokens: u32,
    ) -> Result<()> {
        self.project_with_operator(weights, ProjectionSlots { packed, out }, tokens, false)
    }
    pub(in super::super) fn project_with_operator(
        &self,
        weights: &MmqWeights<'_>,
        slots: ProjectionSlots,
        tokens: u32,
        original: bool,
    ) -> Result<()> {
        let ProjectionSlots { packed, out } = slots;
        let plan = self.project_plan(weights, packed, out, tokens)?;
        self.check_project_alias(&plan, packed, out)?;
        if let Some(integer) = &self.native_integer
            && !original
            && self.project_integer(integer, weights, ProjectionSlots { packed, out }, &plan)?
        {
            return Ok(());
        }
        self.project_stream_k(weights, packed, out, &plan)
    }
    fn project_plan(&self, weights: &MmqWeights<'_>, packed: usize, out: usize, tokens: u32) -> Result<ProjectPlan> {
        self.check()?;
        let l = weights.format.adaptive_layout(tokens, MmqProfile::OriginalAdaptive)?;
        let w = weights.native_buffer()?;
        if !std::ptr::eq(self.context, weights.context) {
            return Err(Error::ContextMismatch);
        }
        let wh = w.handle.ok_or(Error::ContextPoisoned)?;
        wh.validate_projection_extent(w.bytes, 2)?;
        let ph = self.handle(packed, l.packed, 16)?;
        let oh = self.handle(out, l.output, 4)?;
        Ok(ProjectPlan { l, w_bytes: w.bytes, wh, ph, oh })
    }
    fn check_project_alias(&self, plan: &ProjectPlan, packed: usize, out: usize) -> Result<()> {
        let ProjectPlan { w_bytes, wh, ph, oh, .. } = *plan;
        for (h, n) in [(ph, self.buffer(packed)?.bytes), (oh, self.buffer(out)?.bytes)] {
            if wh.overlaps(w_bytes, h, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if ph.overlaps(self.buffer(packed)?.bytes, oh, self.buffer(out)?.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    /// The native integer path for Iq3 gate/up; `Ok(false)` leaves the projection to the generic path.
    fn project_integer(
        &self,
        integer: &native_integer::NativeInteger<'ctx>,
        weights: &MmqWeights<'_>,
        slots: ProjectionSlots,
        plan: &ProjectPlan,
    ) -> Result<bool> {
        let ProjectionSlots { packed, out } = slots;
        if matches!(weights.format, MmqFormat::Iq2SGateUp) {
            return Err(Error::UnsupportedProjection);
        }
        if !matches!(weights.format, MmqFormat::Iq3XxsGateUp) {
            return Ok(false);
        }
        if self.native_activation.is_none() || packed != GROUP || !matches!(out, GATE | UP) {
            return Err(Error::UnsupportedProjection);
        }
        self.check_integer_buffers(integer)?;
        let mut queued = commands()?;
        integer.append(&mut queued, [plan.wh, plan.ph, plan.oh], plan.l)?;
        self.finish_finite(queued, out, plan.l.output / 4, false)?;
        Ok(true)
    }
    fn check_integer_buffers(&self, integer: &native_integer::NativeInteger<'ctx>) -> Result<()> {
        for b in self.buffers.iter().flatten() {
            if integer.overlaps(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)? {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    fn project_stream_k(&self, weights: &MmqWeights<'_>, packed: usize, out: usize, plan: &ProjectPlan) -> Result<()> {
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        e.check()?;
        let l = plan.l;
        let tiles = l.rows / 128;
        let efficiency = 100 * tiles / (e.sms * tiles.div_ceil(e.sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { e.sms };
        let fixup = !tiles.is_multiple_of(grid);
        let temp = if fixup { Some(self.fixup_scratch(grid, plan, packed, out)?) } else { None };
        let commands = self.project_commands(e, weights.format, plan, StreamKLaunch { grid, temp })?;
        self.finish_finite(commands, out, l.output / 4, false)
    }
    fn fixup_scratch(&self, grid: u32, plan: &ProjectPlan, packed: usize, out: usize) -> Result<ffi::BufferHandle> {
        let ProjectPlan { l, w_bytes, wh, ph, oh } = *plan;
        let n = grid as usize * l.tile.width() as usize * 128 * 4;
        let th = self.handle(SCRATCH, n, 4)?;
        for (h, b) in [(wh, w_bytes), (ph, self.buffer(packed)?.bytes), (oh, self.buffer(out)?.bytes)] {
            if th.overlaps(self.buffer(SCRATCH)?.bytes, h, b) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(th)
    }
    fn project_commands(
        &self,
        e: &MmqExperiment<'ctx>,
        format: MmqFormat,
        plan: &ProjectPlan,
        launch: StreamKLaunch,
    ) -> Result<Vec<QueuedCommand>> {
        let ProjectPlan { l, wh, ph, oh, .. } = *plan;
        let StreamKLaunch { grid, temp } = launch;
        let mut commands = commands()?;
        if temp.is_some() {
            commands.push(self.zero_command(SCRATCH, grid as usize * l.tile.width() as usize * 128 * 4)?);
        }
        let f = e.function(format, l.tile, false)?;
        commands.push(QueuedCommand::Project(f, l, grid, ffi::MmqArguments::new(wh, ph, oh, temp, l)));
        if let Some(th) = temp {
            let f = e.function(format, l.tile, true)?;
            commands.push(QueuedCommand::Fixup(f, grid, ffi::MmqFixupArguments::new(oh, th, l)));
        }
        Ok(commands)
    }
    pub fn prepare_gate_up_chunk<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.prepare_gate_up_chunk_with_operator(values, tokens, false)
    }
}

/// The launch grid of a stream-k projection and its optional fixup scratch.
#[derive(Clone, Copy)]
struct StreamKLaunch {
    grid: u32,
    temp: Option<ffi::BufferHandle>,
}
/// Validated handles and layout of one projection; the weight allocation is `w_bytes` long.
#[derive(Clone, Copy)]
struct ProjectPlan {
    l: Layout,
    w_bytes: usize,
    wh: ffi::BufferHandle,
    ph: ffi::BufferHandle,
    oh: ffi::BufferHandle,
}
/// `(bytes, tail)` of the finite proof: Q8 payload plus the dirty-tail guard, or plain f32 words.
fn finite_extent(amount: usize, q8: bool) -> Result<(usize, usize)> {
    let tail = if q8 { 9216 } else { 0 };
    let bytes = if q8 { amount.checked_mul(144).and_then(|n| n.checked_add(tail)) } else { amount.checked_mul(4) }
        .ok_or(Error::InvalidProjectionShape)?;
    Ok((bytes, tail))
}
fn finite_verdict(code: u32, index: usize, q8: bool) -> Result<()> {
    match code {
        0 => Ok(()),
        1 | 3 if q8 => Err(Error::InvalidQ8Activation),
        2 if q8 => Err(Error::InvalidDriverValue("MMQ dirty Q8 tail")),
        1 if !q8 => Err(Error::NonFiniteMmqOutput(finite_output_name(index))),
        _ => Err(Error::InvalidDriverValue("MMQ finite witness")),
    }
}
fn finite_output_name(index: usize) -> &'static str {
    match index {
        GATE => "Gate",
        UP => "Up",
        HIDDEN => "SwiGLU",
        DOWN => "Down",
        _ => "unknown",
    }
}
