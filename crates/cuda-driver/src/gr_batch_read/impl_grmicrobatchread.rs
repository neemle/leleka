//! Moved out of the parent module by STRA-338: impl GrMicrobatchRead.

#[allow(unused_imports)]
use super::*;

impl<'ctx> GrMicrobatchRead<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, tokens: usize, streams: &[f32]) -> Result<Self> {
        checked_row(tokens, 0, 40960)?;
        if streams.len() != tokens * 10240 {
            return Err(Error::InvalidQwenShape);
        }
        if streams.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro input finite"));
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = SIZES.iter().try_fold(RESERVE, |sum, n| {
            sum.checked_add(n * tokens).ok_or(Error::BudgetExceeded)
        })?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let staging = encode(streams)?;
        let mut owner = Self {
            context,
            tokens,
            buffers: std::array::from_fn(|_| None),
            finite_module: None,
            finite: None,
            phase: 0,
            failed: false,
        };
        let result = (|| {
            for (slot, size) in SIZES.into_iter().enumerate() {
                owner.buffers[slot] = Some(context.allocate(size * tokens)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                let module = context.driver.api.load_mmq_resident()?;
                owner.finite_module = Some(module);
                owner.finite = Some(context.driver.api.mmq_resident_function(module, 1)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver();
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            owner.buffers[0]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_owned(staging)?;
            Ok(())
        })();
        if let Err(primary) = result {
            return combine(Err(primary), owner.close());
        }
        Ok(owner)
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn buffer(&self, slot: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handle(&self, slot: usize, row: usize) -> Result<ffi::BufferHandle> {
        let buffer = self.buffer(slot)?;
        let (whole, offset) = checked_row(self.tokens, row, SIZES[slot])?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.len() != whole {
            return Err(Error::InvalidQwenShape);
        }
        buffer
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(whole, offset, SIZES[slot])
    }
    pub(super) fn validate(&self, weights: &[&DeviceBuffer<'_>]) -> Result<()> {
        if self.is_failed() || self.finite_module.is_none() || self.finite.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for (i, buffer) in self.buffers.iter().enumerate() {
            let buffer = buffer.as_ref().ok_or(Error::ContextPoisoned)?;
            self.handle(i, self.tokens - 1)?;
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            for prior in self.buffers[..i].iter().flatten() {
                if handle.overlaps(
                    buffer.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for weight in weights {
                if !std::ptr::eq(self.context, weight.context) {
                    return Err(Error::ContextMismatch);
                }
                if handle.overlaps(
                    buffer.bytes,
                    weight.handle.ok_or(Error::ContextPoisoned)?,
                    weight.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    pub(super) fn row_arguments(
        &self,
        row: usize,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<[Arguments; 6]> {
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        let sizes = [40960, 6553600, 6553600, 81920];
        let mut w = [self.handle(0, row)?; 4];
        for (i, weight) in weights.iter().enumerate() {
            if weight.len() != sizes[i] {
                return Err(Error::InvalidQwenShape);
            }
            w[i] = weight.handle.ok_or(Error::ContextPoisoned)?;
        }
        let mut h = [self.handle(0, row)?; 8];
        for (i, handle) in h.iter_mut().enumerate() {
            *handle = self.handle(i, row)?;
        }
        let sets: [&[ffi::BufferHandle]; 6] = [
            &[h[0], w[0], h[1]],
            &[w[1], h[1], h[2]],
            &[h[2], h[3]],
            &[w[2], h[3], h[4]],
            &[h[1], h[4], h[5], h[6]],
            &[w[3], h[1], h[7]],
        ];
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(6)
            .map_err(|_| Error::HostAllocation)?;
        for (operation, set) in OPS.into_iter().zip(sets) {
            let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
            asset.validate(operation)?;
            let layout = operation.layout();
            let mut handles = [set[0]; 9];
            handles[..set.len()].copy_from_slice(set);
            ranges_layout(operation, layout, handles, layout.bytes, false)?;
            prepared.push(Arguments::with_layout(operation, layout, handles, epsilon));
        }
        prepared.try_into().map_err(|_| Error::InvalidQwenShape)
    }
    // Seven separate actual status words per row preserve complete ordered
    // Norm/Down/Silu/Up/products/mixed/inject refusal arbitration. The reused
    // integer finite kernel sets bit0 only and scans every actual F32 word.
    pub fn read(&mut self, weights: [&DeviceBuffer<'_>; 4], epsilon: f32) -> Result<GrMicroValues> {
        if self.phase != 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate(&weights)?;
        let mut arguments = Vec::new();
        arguments
            .try_reserve_exact(self.tokens)
            .map_err(|_| Error::HostAllocation)?;
        let mut scans = Vec::new();
        scans
            .try_reserve_exact(self.tokens * 7)
            .map_err(|_| Error::HostAllocation)?;
        for row in 0..self.tokens {
            arguments.push(self.row_arguments(row, weights, epsilon)?);
            for (stage, slot) in [1, 2, 3, 4, 5, 6, 7].into_iter().enumerate() {
                let status = self.handle(10, row)?.checked_subspan(32, stage * 4, 4)?;
                scans.push(ffi::MmqResidentArguments::finite(
                    self.handle(slot, row)?,
                    status,
                    0,
                    (SIZES[slot] / 4) as u32,
                    0,
                ));
            }
        }
        let zero = vec![0u8; 32 * self.tokens];
        let mut readback = vec![0u8; 32 * self.tokens];
        let guard = self.context.enter()?;
        let kernels = (|| {
            let mut result = Vec::new();
            result
                .try_reserve_exact(6)
                .map_err(|_| Error::HostAllocation)?;
            for operation in OPS {
                result.push(registered(
                    self.context,
                    &self.context.qwen_kernels,
                    qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?,
                )?);
            }
            Ok(result)
        })();
        let kernels = match kernels {
            Ok(kernels) => kernels,
            Err(error) => {
                let pop = guard.finish();
                if pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                return combine(Err(error), pop);
            }
        };
        let status = self.buffer(10)?.handle.ok_or(Error::ContextPoisoned)?;
        let finite = self.finite.ok_or(Error::ContextPoisoned)?;
        let mut commands = self.context.driver.api.copy_from(status, &zero);
        let initialized = commands.is_ok();
        let mut completed_scans = 0usize;
        for (row, row_args) in arguments.iter_mut().enumerate() {
            for stage in 0..6 {
                if commands.is_err() {
                    break;
                }
                commands = self.context.driver.api.launch_qwen(
                    kernels[stage].function,
                    OPS[stage],
                    &mut row_args[stage],
                );
                if commands.is_ok() {
                    let scan_stage = if stage == 5 { 6 } else { stage };
                    let words = SIZES[[1, 2, 3, 4, 5, 7][stage]] / 4;
                    commands = self.context.driver.api.launch_mmq_resident(
                        finite,
                        words as u32,
                        &mut scans[row * 7 + scan_stage],
                    );
                    if commands.is_ok() {
                        completed_scans += 1;
                    }
                }
                if stage == 4 && commands.is_ok() {
                    commands = self.context.driver.api.launch_mmq_resident(
                        finite,
                        2560,
                        &mut scans[row * 7 + 5],
                    );
                    if commands.is_ok() {
                        completed_scans += 1;
                    }
                }
            }
            if commands.is_err() {
                break;
            }
        }
        let read_status = if initialized {
            self.context.driver.api.copy_to(status, &mut readback)
        } else {
            Ok(())
        };
        let status_read = initialized && read_status.is_ok();
        let commands = combine(commands, read_status);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget((arguments, scans, zero, readback));
        } else {
            // A later enqueue failure cannot replace an earlier completed
            // numeric refusal. Only actually enqueued scans, successful
            // status readback and confirmed sync/pop authorize this ordering.
            if status_read {
                let mut scan_index = 0usize;
                for row in readback.chunks_exact(32) {
                    for (stage, bytes) in row.chunks_exact(4).take(7).enumerate() {
                        if scan_index >= completed_scans {
                            break;
                        }
                        scan_index += 1;
                        let flag = u32::from_le_bytes(
                            bytes.try_into().map_err(|_| Error::InvalidQwenShape)?,
                        );
                        if flag & !1 != 0 {
                            self.failed = true;
                            return Err(Error::InvalidDriverValue("GR micro finite status"));
                        }
                        if flag != 0 {
                            return Err(Error::NonFiniteMmqOutput(STAGES[stage]));
                        }
                    }
                }
            }
            combine(combine(commands, sync), pop)?;
            let mixed = decode(self.buffer(6)?)?;
            let inject = decode(self.buffer(7)?)?;
            self.phase = 1;
            return Ok(GrMicroValues { mixed, inject });
        }
        combine(combine(commands, sync), pop)
            .map(|()| unreachable!("uncertain completion is an error"))
    }
    /// Original residual write consumes retained real input and injection banks.
    /// Blocks are the only new upload. Completed candidate is retained as the
    /// next input bank, while canonical host values remain truthful.
    pub fn inject(&mut self, blocks: &[f32]) -> Result<Box<[f32]>> {
        if self.phase != 1 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate(&[])?;
        if blocks.len() != self.tokens * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if blocks.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro block finite"));
        }
        let staging = encode(blocks)?;
        let mut arguments = Vec::new();
        let mut scans = Vec::new();
        arguments
            .try_reserve_exact(self.tokens)
            .map_err(|_| Error::HostAllocation)?;
        scans
            .try_reserve_exact(self.tokens)
            .map_err(|_| Error::HostAllocation)?;
        let operation = Operation::InjectResidual;
        let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
        asset.validate(operation)?;
        for row in 0..self.tokens {
            let layout = operation.layout();
            let mut handles = [self.handle(0, row)?; 9];
            for (i, slot) in [0, 8, 7, 9].into_iter().enumerate() {
                handles[i] = self.handle(slot, row)?;
            }
            ranges_layout(operation, layout, handles, layout.bytes, false)?;
            arguments.push(Arguments::with_layout(operation, layout, handles, 0.));
            scans.push(ffi::MmqResidentArguments::finite(
                handles[3],
                self.handle(10, row)?.checked_subspan(32, 28, 4)?,
                0,
                10240,
                0,
            ));
        }
        let zero = vec![0u8; 32 * self.tokens];
        let mut readback = vec![0u8; 32 * self.tokens];
        let status = self.buffer(10)?.handle.ok_or(Error::ContextPoisoned)?;
        let block = self.buffer(8)?.handle.ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let kernel = match registered(self.context, &self.context.qwen_kernels, asset) {
            Ok(kernel) => kernel,
            Err(error) => {
                let pop = guard.finish();
                if pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                return combine(Err(error), pop);
            }
        };
        let mut commands = self.context.driver.api.copy_from(block, &staging);
        if commands.is_ok() {
            commands = self.context.driver.api.copy_from(status, &zero);
        }
        let initialized = commands.is_ok();
        let mut completed_scans = 0usize;
        for (args, scan) in arguments.iter_mut().zip(scans.iter_mut()) {
            if commands.is_err() {
                break;
            }
            commands = self
                .context
                .driver
                .api
                .launch_qwen(kernel.function, operation, args);
            if commands.is_ok() {
                commands = self.context.driver.api.launch_mmq_resident(
                    self.finite.ok_or(Error::ContextPoisoned)?,
                    10240,
                    scan,
                );
            }
            if commands.is_ok() {
                completed_scans += 1;
            }
        }
        let read_status = if initialized {
            self.context.driver.api.copy_to(status, &mut readback)
        } else {
            Ok(())
        };
        let status_read = initialized && read_status.is_ok();
        let commands = combine(commands, read_status);
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget((arguments, scans, staging, zero, readback));
            return combine(combine(commands, sync), pop)
                .map(|()| unreachable!("uncertain completion"));
        }
        if status_read {
            for row in readback.chunks_exact(32).take(completed_scans) {
                let flag = u32::from_le_bytes(
                    row[28..32]
                        .try_into()
                        .map_err(|_| Error::InvalidQwenShape)?,
                );
                if flag & !1 != 0 {
                    self.failed = true;
                    return Err(Error::InvalidDriverValue("GR micro candidate status"));
                }
                if flag != 0 {
                    return Err(Error::NonFiniteMmqOutput("GR inject candidate"));
                }
            }
        }
        combine(combine(commands, sync), pop)?;
        let values = decode(self.buffer(9)?)?;
        self.buffers.swap(0, 9);
        self.phase = 0;
        Ok(values)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for slot in self.buffers.iter_mut().rev() {
            if let Some(buffer) = slot.take() {
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    self.context.retain_driver();
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                result = combine(result, release);
            }
        }
        self.finite = None;
        if let Some(module) = self.finite_module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => combine(self.context.driver.api.unload(module), guard.finish()),
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
