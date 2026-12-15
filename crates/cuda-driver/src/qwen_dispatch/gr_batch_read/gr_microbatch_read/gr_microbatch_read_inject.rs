//! Residual inject of the GR micro-batch read: uploads the blocks, runs the inject kernel and finite scan per row,
//! publishes the candidate as the next input bank, and closes the owner (buffers and helper module).

use super::{
    Arguments, Error, FixedKernel, GrMicrobatchRead, Operation, Result, combine, decode, encode, ffi, qwen_ffi,
    ranges_layout, registered,
};

impl<'ctx> GrMicrobatchRead<'ctx> {
    /// Original residual write consumes retained real input and injection banks.
    /// Blocks are the only new upload. Completed candidate is retained as the
    /// next input bank, while canonical host values remain truthful.
    pub fn inject(&mut self, blocks: &[f32]) -> Result<Box<[f32]>> {
        self.inject_admit(blocks)?;
        let staging = encode(blocks)?;
        let (mut arguments, mut scans) = self.inject_arguments()?;
        let zero = vec![0u8; 32 * self.tokens];
        let mut readback = vec![0u8; 32 * self.tokens];
        let handles = self.inject_handles()?;
        let guard = self.context.enter()?;
        let (kernel, guard) = self.inject_kernel_guarded(guard)?;
        let io = (handles, (staging.as_slice(), zero.as_slice(), &mut readback[..]));
        let (commands, completed_scans, status_read) =
            self.inject_enqueue(&kernel, (&mut arguments, &mut scans), io)?;
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        let keep = (arguments, scans, staging, zero, readback);
        self.inject_complete((commands, sync, pop), keep, (status_read, completed_scans))
    }

    /// `(block, status)` buffer handles.
    fn inject_handles(&self) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let block = self.buffer(8)?.handle.ok_or(Error::ContextPoisoned)?;
        let status = self.buffer(10)?.handle.ok_or(Error::ContextPoisoned)?;
        Ok((block, status))
    }

    fn inject_admit(&self, blocks: &[f32]) -> Result<()> {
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
        Ok(())
    }

    /// Per-row inject-residual arguments and the finite scan over each candidate row.
    #[allow(clippy::type_complexity)]
    fn inject_arguments(&self) -> Result<(Vec<Arguments>, Vec<ffi::MmqResidentArguments>)> {
        let mut arguments = Vec::new();
        let mut scans = Vec::new();
        arguments.try_reserve_exact(self.tokens).map_err(|_| Error::HostAllocation)?;
        scans.try_reserve_exact(self.tokens).map_err(|_| Error::HostAllocation)?;
        let operation = Operation::InjectResidual;
        let asset = qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?;
        asset.validate(operation)?;
        for row in 0..self.tokens {
            let (args, scan) = self.inject_row_arguments(operation, row)?;
            arguments.push(args);
            scans.push(scan);
        }
        Ok((arguments, scans))
    }

    fn inject_row_arguments(&self, operation: Operation, row: usize) -> Result<(Arguments, ffi::MmqResidentArguments)> {
        let layout = operation.layout();
        let mut handles = [self.handle(0, row)?; 9];
        for (i, slot) in [0, 8, 7, 9].into_iter().enumerate() {
            handles[i] = self.handle(slot, row)?;
        }
        ranges_layout(operation, layout, handles, layout.bytes, false)?;
        let args = Arguments::with_layout(operation, layout, handles, 0.);
        let status = self.handle(10, row)?.checked_subspan(32, 28, 4)?;
        Ok((args, ffi::MmqResidentArguments::finite(handles[3], status, 0, 10240, 0)))
    }

    /// The registered inject kernel; a failure pops the context guard first (and fails the inject when the pop fails).
    fn inject_kernel_guarded<'g>(
        &mut self,
        guard: crate::CurrentGuard<'g, 'ctx>,
    ) -> Result<(FixedKernel, crate::CurrentGuard<'g, 'ctx>)> {
        let asset = qwen_ffi::asset(Operation::InjectResidual).ok_or(Error::UnsupportedQwenOperation)?;
        match registered(self.context, &self.context.qwen_kernels, asset) {
            Ok(kernel) => Ok((kernel, guard)),
            Err(error) => {
                let pop = guard.finish();
                if pop.is_err() {
                    self.failed = true;
                    self.context.poison();
                    self.context.retain_driver();
                }
                combine(Err(error), pop)
            }
        }
    }

    /// Uploads the blocks and resets the status, enqueues every row's kernel and scan, and reads the status back;
    /// returns the enqueue status, the number of scans enqueued and whether the status readback succeeded.
    #[allow(clippy::type_complexity)]
    fn inject_enqueue(
        &self,
        kernel: &FixedKernel,
        (arguments, scans): (&mut [Arguments], &mut [ffi::MmqResidentArguments]),
        ((block, status), (staging, zero, readback)): (
            (ffi::BufferHandle, ffi::BufferHandle),
            (&[u8], &[u8], &mut [u8]),
        ),
    ) -> Result<(Result<()>, usize, bool)> {
        let mut commands = self.context.driver.api.copy_from(block, staging);
        if commands.is_ok() {
            commands = self.context.driver.api.copy_from(status, zero);
        }
        let initialized = commands.is_ok();
        let mut completed_scans = 0usize;
        for (args, scan) in arguments.iter_mut().zip(scans.iter_mut()) {
            if commands.is_err() {
                break;
            }
            commands = self.inject_row(kernel, args, scan)?;
            completed_scans += usize::from(commands.is_ok());
        }
        let read_status = if initialized { self.context.driver.api.copy_to(status, readback) } else { Ok(()) };
        let status_read = initialized && read_status.is_ok();
        Ok((combine(commands, read_status), completed_scans, status_read))
    }

    /// One row's inject kernel and, when it enqueued, its finite scan.
    fn inject_row(
        &self,
        kernel: &FixedKernel,
        args: &mut Arguments,
        scan: &mut ffi::MmqResidentArguments,
    ) -> Result<Result<()>> {
        let mut commands = self.context.driver.api.launch_qwen(kernel.function, Operation::InjectResidual, args);
        if commands.is_ok() {
            let finite = self.finite.ok_or(Error::ContextPoisoned)?;
            commands = self.context.driver.api.launch_mmq_resident(finite, 10240, scan);
        }
        Ok(commands)
    }

    /// Settles the drain: a failed sync or pop leaks the owned host ABI; otherwise the candidate statuses are
    /// checked before any enqueue error, then the candidate becomes the next input bank.
    #[allow(clippy::type_complexity)]
    fn inject_complete(
        &mut self,
        (commands, sync, pop): (Result<()>, Result<()>, Result<()>),
        keep: (Vec<Arguments>, Vec<ffi::MmqResidentArguments>, Vec<u8>, Vec<u8>, Vec<u8>),
        (status_read, completed_scans): (bool, usize),
    ) -> Result<Box<[f32]>> {
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(keep);
            return combine(combine(commands, sync), pop).map(|()| unreachable!("uncertain completion"));
        }
        if status_read {
            self.inject_check_flags(&keep.4, completed_scans)?;
        }
        combine(combine(commands, sync), pop)?;
        self.inject_publish()
    }

    /// The candidate becomes the next input bank.
    fn inject_publish(&mut self) -> Result<Box<[f32]>> {
        let values = decode(self.buffer(9)?)?;
        self.buffers.swap(0, 9);
        self.phase = 0;
        Ok(values)
    }

    fn inject_check_flags(&mut self, readback: &[u8], completed_scans: usize) -> Result<()> {
        for row in readback.as_chunks::<32>().0.iter().take(completed_scans) {
            let flag = u32::from_le_bytes(row[28..32].try_into().map_err(|_| Error::InvalidQwenShape)?);
            if flag & !1 != 0 {
                self.failed = true;
                return Err(Error::InvalidDriverValue("GR micro candidate status"));
            }
            if flag != 0 {
                return Err(Error::NonFiniteMmqOutput("GR inject candidate"));
            }
        }
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let result = self.close_buffers();
        self.close_module(result)
    }

    fn close_buffers(&mut self) -> Result<()> {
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
        result
    }

    fn close_module(&mut self, mut result: Result<()>) -> Result<()> {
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
