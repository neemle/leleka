//! Moved out of the parent module by STRA-338: impl MmqWorkspace (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MmqWorkspace<'ctx> {
    pub(in super::super) fn finish_finite(
        &self,
        mut commands: Vec<QueuedCommand>,
        index: usize,
        amount: usize,
        q8: bool,
    ) -> Result<()> {
        let tail = if q8 { 9216 } else { 0 };
        let bytes = if q8 {
            amount.checked_mul(144).and_then(|n| n.checked_add(tail))
        } else {
            amount.checked_mul(4)
        }
        .ok_or(Error::InvalidProjectionShape)?;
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
            ffi::MmqResidentArguments::finite(
                source,
                status,
                u32::from(q8),
                amount as u32,
                tail as u32,
            ),
        ));
        match self.run_queued(commands, Some(status))? {
            0 => Ok(()),
            1 | 3 if q8 => Err(Error::InvalidQ8Activation),
            2 if q8 => Err(Error::InvalidDriverValue("MMQ dirty Q8 tail")),
            1 if !q8 => Err(Error::NonFiniteMmqOutput(match index {
                GATE => "Gate",
                UP => "Up",
                HIDDEN => "SwiGLU",
                DOWN => "Down",
                _ => "unknown",
            })),
            _ => Err(Error::InvalidDriverValue("MMQ finite witness")),
        }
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
        let ih = self.handle(input, l.input, 16)?;
        let qh = self.handle(packed, l.packed, 16)?;
        if ih.overlaps(self.buffer(input)?.bytes, qh, self.buffer(packed)?.bytes) {
            return Err(Error::OutputAliasesInput);
        }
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

    pub(in super::super) fn quantize_native(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
        self.check()?;
        let ih = self.handle(input, l.input, 16)?;
        let qh = self.handle(packed, l.packed, 16)?;
        let sh = self.handle(STATUS, 4, 4)?;
        let sources = [
            (ih, self.buffer(input)?.bytes),
            (qh, self.buffer(packed)?.bytes),
            (sh, 4),
        ];
        for i in 0..sources.len() {
            for j in i + 1..sources.len() {
                if sources[i]
                    .0
                    .overlaps(sources[i].1, sources[j].0, sources[j].1)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let n = self
            .native_activation
            .as_ref()
            .ok_or(Error::InvalidProjectionShape)?;
        let nh = n.buffer()?.handle.ok_or(Error::ContextPoisoned)?;
        for b in self.buffers.iter().flatten() {
            if nh.overlaps(
                native_activation::CHARGE,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let mut cmds = commands()?;
        cmds.push(self.zero_command(STATUS, 4)?);
        n.append(&mut cmds, ih, qh, sh, l)?;
        // Preserve native status bits: never zero between native quantize and proof.
        cmds.push(QueuedCommand::Helper(
            self.kernel(1)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::finite(qh, sh, 1, (l.payload / 144) as u32, 9216),
        ));
        match self.run_queued(cmds, Some(sh))? {
            0 => Ok(()),
            _ => Err(Error::InvalidQ8Activation),
        }
    }

    pub(in super::super) fn project(
        &self,
        weights: &MmqWeights<'_>,
        packed: usize,
        out: usize,
        tokens: u32,
    ) -> Result<()> {
        self.project_with_operator(weights, packed, out, tokens, false)
    }
    pub(in super::super) fn project_with_operator(
        &self,
        weights: &MmqWeights<'_>,
        packed: usize,
        out: usize,
        tokens: u32,
        original: bool,
    ) -> Result<()> {
        self.check()?;
        let l = weights
            .format
            .adaptive_layout(tokens, MmqProfile::OriginalAdaptive)?;
        let w = weights.native_buffer()?;
        if !std::ptr::eq(self.context, weights.context) {
            return Err(Error::ContextMismatch);
        }
        let wh = w.handle.ok_or(Error::ContextPoisoned)?;
        wh.validate_projection_extent(w.bytes, 2)?;
        let ph = self.handle(packed, l.packed, 16)?;
        let oh = self.handle(out, l.output, 4)?;
        for (h, n) in [
            (ph, self.buffer(packed)?.bytes),
            (oh, self.buffer(out)?.bytes),
        ] {
            if wh.overlaps(w.bytes, h, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if ph.overlaps(self.buffer(packed)?.bytes, oh, self.buffer(out)?.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        if let Some(integer) = &self.native_integer
            && !original
        {
            if matches!(weights.format, MmqFormat::Iq2SGateUp) {
                return Err(Error::UnsupportedProjection);
            }
            if matches!(weights.format, MmqFormat::Iq3XxsGateUp) {
                if self.native_activation.is_none() || packed != GROUP || !matches!(out, GATE | UP)
                {
                    return Err(Error::UnsupportedProjection);
                }
                for b in self.buffers.iter().flatten() {
                    if integer.overlaps(b.handle.ok_or(Error::ContextPoisoned)?, b.bytes)? {
                        return Err(Error::OutputAliasesInput);
                    }
                }
                let mut queued = commands()?;
                integer.append(&mut queued, wh, ph, oh, l)?;
                return self.finish_finite(queued, out, l.output / 4, false);
            }
        }
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        e.check()?;
        let tiles = l.rows / 128;
        let efficiency = 100 * tiles / (e.sms * tiles.div_ceil(e.sms));
        let grid = if efficiency >= 90 || crate::arch_ptx::stream_k_off() { tiles } else { e.sms };
        let fixup = !tiles.is_multiple_of(grid);
        let temp = if fixup {
            let n = grid as usize * l.tile.width() as usize * 128 * 4;
            let th = self.handle(SCRATCH, n, 4)?;
            for (h, b) in [
                (wh, w.bytes),
                (ph, self.buffer(packed)?.bytes),
                (oh, self.buffer(out)?.bytes),
            ] {
                if th.overlaps(self.buffer(SCRATCH)?.bytes, h, b) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            Some(th)
        } else {
            None
        };
        let mut commands = commands()?;
        if fixup {
            commands.push(
                self.zero_command(SCRATCH, grid as usize * l.tile.width() as usize * 128 * 4)?,
            );
        }
        let f = e.function(weights.format, l.tile, false)?;
        commands.push(QueuedCommand::Project(
            f,
            l,
            grid,
            ffi::MmqArguments::new(wh, ph, oh, temp, l),
        ));
        if let Some(th) = temp {
            let f = e.function(weights.format, l.tile, true)?;
            commands.push(QueuedCommand::Fixup(
                f,
                grid,
                ffi::MmqFixupArguments::new(oh, th, l),
            ));
        }
        self.finish_finite(commands, out, l.output / 4, false)
    }
    pub fn prepare_gate_up_chunk<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.prepare_gate_up_chunk_with_operator(values, tokens, false)
    }
}
