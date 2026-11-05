//! Moved out of the parent module by STRA-338: impl MmqWorkspace.

#[allow(unused_imports)]
use super::*;

impl<'ctx> MmqWorkspace<'ctx> {
    pub(super) fn new(
        context: &'ctx Context<'ctx>,
        native_policy: bool,
        integer_policy: bool,
    ) -> Result<Self> {
        if integer_policy {
            if context.is_poisoned() || context.handle.is_none() {
                return Err(Error::ContextPoisoned);
            }
            // Refuse before allocating any module/buffer until compiled artifact is sealed.
            native_integer::asset()?;
            if !native_policy {
                return Err(Error::UnsupportedProjection);
            }
        }
        let experiment = context.mmq_experiment()?;
        let scratch = (experiment.sms as usize)
            .checked_mul(64 * 128 * 4)
            .ok_or(Error::BudgetExceeded)?;
        let sizes = [
            655360, 193536, 193536, 163840, 163840, 163840, 82944, 655360, scratch, 256, 4,
        ];
        let charge = sizes.iter().try_fold(
            if native_policy {
                native_activation::CHARGE
                    + if integer_policy {
                        native_integer::CHARGE
                    } else {
                        0
                    }
            } else {
                0
            },
            |a, b| a.checked_add(*b).ok_or(Error::BudgetExceeded),
        )?;
        if context
            .allocated_bytes()
            .checked_add(charge)
            .is_none_or(|n| n > context.budget)
        {
            return combine(Err(Error::BudgetExceeded), experiment.close());
        }
        let mut owner = Self {
            experiment: Some(experiment),
            context,
            helper: None,
            functions: None,
            buffers: std::array::from_fn(|_| None),
            failed: false,
            native_activation: None,
            native_integer: None,
            original_group: None,
        };
        let result = (|| {
            if native_policy {
                owner.native_activation = Some(native_activation::NativeActivation::new(context)?);
            }
            if integer_policy {
                owner.native_integer = Some(native_integer::NativeInteger::new(context)?);
            }
            let guard = context.enter()?;
            let loaded = (|| {
                let m = context.driver.api.load_mmq_resident()?;
                owner.helper = Some(m);
                let mut fs = Vec::new();
                fs.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
                for k in 0..3 {
                    fs.push(context.driver.api.mmq_resident_function(m, k)?);
                }
                owner.functions = Some(fs.try_into().map_err(|_| Error::InvalidProjectionShape)?);
                Ok(())
            })();
            combine(loaded, guard.finish())?;
            for (i, size) in sizes.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(size)?);
            }
            Ok(())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers
            .iter()
            .flatten()
            .map(|b| b.bytes)
            .sum::<usize>()
            + self
                .original_group
                .as_ref()
                .map_or(0, |b| b.allocated_bytes())
            + self
                .native_activation
                .as_ref()
                .map_or(0, |_| native_activation::CHARGE)
            + self
                .native_integer
                .as_ref()
                .map_or(0, |_| native_integer::CHARGE)
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.failed
            || self.context.is_poisoned()
            || self.context.handle.is_none()
            || self.functions.is_none()
            || self.experiment.is_none()
            || self.buffers.iter().any(Option::is_none)
        {
            return Err(Error::ContextPoisoned);
        }
        if let Some(integer) = &self.native_integer {
            integer.check()?;
            let native = self
                .native_activation
                .as_ref()
                .ok_or(Error::UnsupportedProjection)?
                .buffer()?;
            if integer.overlaps(native.handle.ok_or(Error::ContextPoisoned)?, native.bytes)? {
                return Err(Error::OutputAliasesInput);
            }
        }
        if let Some(native) = &self.native_activation {
            native.check()?;
        }
        Ok(())
    }
    pub(super) fn buffer(&self, index: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        self.buffers[index].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handle(&self, index: usize, bytes: usize, alignment: u64) -> Result<ffi::BufferHandle> {
        let b = self.buffer(index)?;
        if bytes == 0 || bytes > b.bytes {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.bytes, alignment)?;
        Ok(h)
    }
    pub(super) fn kernel(&self, kind: usize) -> Result<ffi::FunctionHandle> {
        self.check()?;
        self.functions
            .ok_or(Error::ContextPoisoned)
            .map(|f| f[kind])
    }
    pub(super) fn fail<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.failed = true;
        }
        r
    }
    pub(super) fn zero_command(&self, index: usize, bytes: usize) -> Result<QueuedCommand> {
        if !bytes.is_multiple_of(4) {
            return Err(Error::InvalidProjectionShape);
        }
        let h = self.handle(index, bytes, 4)?;
        Ok(QueuedCommand::Helper(
            self.kernel(0)?,
            (bytes / 4) as u32,
            ffi::MmqResidentArguments::zero(h, (bytes / 4) as u32),
        ))
    }
    #[cfg(test)]
    pub(super) fn zero(&self, index: usize, bytes: usize) -> Result<()> {
        let mut commands = commands()?;
        commands.push(self.zero_command(index, bytes)?);
        self.run_queued(commands, None).map(|_| ())
    }
    pub(super) fn run_queued(
        &self,
        mut commands: Vec<QueuedCommand>,
        status: Option<ffi::BufferHandle>,
    ) -> Result<u32> {
        self.check()?;
        if commands.is_empty() || commands.len() > 5 {
            return Err(Error::InvalidProjectionShape);
        }
        // Owned host destination, never a borrowed stack slice given to CUDA.
        // Even a failed copy can describe prior work and must retain its storage.
        let mut staging = bytes(4)?;
        let guard = self.context.enter()?;
        let mut operation = Ok(());
        for command in &mut commands {
            operation = command.launch(self.context);
            if operation.is_err() {
                break;
            }
        }
        if operation.is_ok()
            && let Some(status) = status
        {
            operation = self.context.driver.api.copy_to(status, &mut staging);
        }
        if operation.is_err() {
            self.context.poisoned.set(true);
        }
        // Identical primary/sync/pop precedence to Context::complete_launch.
        // No argument or status owner can drop before all attempted work ends.
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if sync.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
            std::mem::forget((commands, staging));
            return combine(combine(operation, sync), pop).map(|_| 0);
        }
        combine(combine(operation, sync), pop)?;
        Ok(u32::from_le_bytes(staging.as_chunks::<4>().0[0]))
    }
    pub(super) fn finish_finite(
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
    pub(super) fn finite(&self, index: usize, amount: usize, q8: bool) -> Result<()> {
        self.finish_finite(commands()?, index, amount, q8)
    }
    pub(super) fn quantize(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
        self.quantize_with_operator(input, packed, l, false)
    }
    pub(super) fn quantize_with_operator(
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

    pub(super) fn quantize_native(&self, input: usize, packed: usize, l: Layout) -> Result<()> {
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

    pub(super) fn project(
        &self,
        weights: &MmqWeights<'_>,
        packed: usize,
        out: usize,
        tokens: u32,
    ) -> Result<()> {
        self.project_with_operator(weights, packed, out, tokens, false)
    }
    pub(super) fn project_with_operator(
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
    /// Mint an affine Original-prompt activation using the actual D4 quantizer,
    /// independently of this workspace's optional native integer operators.
    pub fn prepare_original_gate_up_chunk<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.check()?;
        let e = self.experiment.as_ref().ok_or(Error::ContextPoisoned)?;
        if e.original_functions.is_none() || e.original_fixups.is_none() {
            return Err(Error::UnsupportedProjection);
        }
        self.prepare_gate_up_chunk_with_operator(values, tokens, true)
    }
    pub(super) fn prepare_gate_up_chunk_with_operator<'lease>(
        &'lease mut self,
        values: &[f32],
        tokens: u32,
        original: bool,
    ) -> Result<MmqChunkActivation<'lease, 'ctx>> {
        self.check()?;
        let l = MmqFormat::Iq3XxsGateUp.layout(tokens)?;
        if values.len() != l.input / 4 || values.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidQ8Activation);
        }
        let mut b = bytes(l.input)?;
        for (v, d) in values.iter().zip(b.as_chunks_mut::<4>().0) {
            *d = v.to_le_bytes();
        }
        let r = (|| {
            let dst = self.buffers[INPUT].as_mut().ok_or(Error::ContextPoisoned)?;
            // Only the complete current source prefix is read by the closed quantizer.
            dst.copy_from_range(0, &b)?;
            self.quantize_with_operator(INPUT, CHUNK, l, original)
        })();
        if matches!(
            &r,
            Err(Error::Driver { .. }) | Err(Error::Multiple { .. }) | Err(Error::UnexpectedContext)
        ) {
            self.context.poisoned.set(true);
        }
        self.fail(r)?;
        Ok(MmqChunkActivation {
            workspace: self,
            tokens,
            original,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut r = self.original_group.take().map_or(Ok(()), |n| n.close());
        r = combine(r, self.native_integer.take().map_or(Ok(()), |n| n.close()));
        r = combine(
            r,
            self.native_activation.take().map_or(Ok(()), |n| n.close()),
        );
        for b in &mut self.buffers {
            if let Some(b) = b.take() {
                let step = b.release();
                if step.is_err() {
                    self.context.poisoned.set(true);
                }
                r = combine(r, step);
            }
        }
        if let Some(m) = self.helper.take() {
            let step = match self.context.enter() {
                Ok(g) => combine(self.context.driver.api.unload(m), g.finish()),
                Err(e) => Err(e),
            };
            if step.is_err() {
                self.context.poisoned.set(true);
            }
            r = combine(r, step);
        }
        if let Some(e) = self.experiment.take() {
            r = combine(r, e.close());
        }
        r
    }
}
