//! Moved out of the parent module by STRA-338: impl GrMicrobatchRead (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> GrMicrobatchRead<'ctx> {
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
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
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
