//! The read of the GR micro-batch: per row the six GR kernels each followed by a finite scan, enqueued, fenced and
//! settled so an earlier numerical refusal wins over a later enqueue failure; products are decoded on success.

use super::{
    Arguments, DeviceBuffer, Error, FixedKernel, GrMicroValues, GrMicrobatchRead, OPS, Result, SIZES, STAGES, combine,
    decode, ffi, qwen_ffi, registered,
};

/// The six registered GR kernels and the finite-scan function of one micro-batch launch.
#[derive(Clone, Copy)]
struct MicroKernels<'a> {
    kernels: &'a [FixedKernel],
    finite: ffi::FunctionHandle,
}

impl<'ctx> GrMicrobatchRead<'ctx> {
    // Seven separate actual status words per row preserve complete ordered
    // Norm/Down/Silu/Up/products/mixed/inject refusal arbitration. The reused
    // integer finite kernel sets bit0 only and scans every actual F32 word.
    pub fn read(&mut self, weights: [&DeviceBuffer<'_>; 4], epsilon: f32) -> Result<GrMicroValues> {
        if self.phase != 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.validate(&weights)?;
        let (mut arguments, mut scans) = self.micro_arguments(weights, epsilon)?;
        let zero = vec![0u8; 32 * self.tokens];
        let mut readback = vec![0u8; 32 * self.tokens];
        let guard = self.context.enter()?;
        let (kernels, guard) = self.micro_kernels_guarded(guard)?;
        let (commands, completed_scans, status_read) =
            self.micro_enqueue(&kernels, (&mut arguments, &mut scans), (&zero, &mut readback))?;
        let sync = self.context.driver.api.synchronize();
        let pop = guard.finish();
        let keep = (arguments, scans, zero, readback);
        self.micro_complete((commands, sync, pop), keep, (status_read, completed_scans))
    }

    /// The registered kernels; a failure pops the context guard first (and fails the read when the pop fails).
    fn micro_kernels_guarded<'g>(
        &mut self,
        guard: crate::CurrentGuard<'g, 'ctx>,
    ) -> Result<(Vec<FixedKernel>, crate::CurrentGuard<'g, 'ctx>)> {
        match self.micro_kernels() {
            Ok(kernels) => Ok((kernels, guard)),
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

    /// Resets the status words, enqueues all rows and reads the status back; returns the enqueue status, the
    /// number of scans enqueued and whether the status readback succeeded.
    #[allow(clippy::type_complexity)]
    fn micro_enqueue(
        &self,
        kernels: &[FixedKernel],
        (arguments, scans): (&mut [[Arguments; 6]], &mut [ffi::MmqResidentArguments]),
        (zero, readback): (&[u8], &mut [u8]),
    ) -> Result<(Result<()>, usize, bool)> {
        let status = self.buffer(10)?.handle.ok_or(Error::ContextPoisoned)?;
        let finite = self.finite.ok_or(Error::ContextPoisoned)?;
        let commands = self.context.driver.api.copy_from(status, zero);
        let initialized = commands.is_ok();
        let (commands, completed_scans) = self.micro_launch(kernels, finite, (arguments, scans), commands);
        let read_status = if initialized { self.context.driver.api.copy_to(status, readback) } else { Ok(()) };
        let status_read = initialized && read_status.is_ok();
        Ok((combine(commands, read_status), completed_scans, status_read))
    }

    /// Settles the drain: a failed sync or pop leaves the owned host ABI leaked; otherwise the finite statuses
    /// are checked before any enqueue error and the products are decoded.
    #[allow(clippy::type_complexity)]
    fn micro_complete(
        &mut self,
        (commands, sync, pop): (Result<()>, Result<()>, Result<()>),
        keep: (Vec<[Arguments; 6]>, Vec<ffi::MmqResidentArguments>, Vec<u8>, Vec<u8>),
        (status_read, completed_scans): (bool, usize),
    ) -> Result<GrMicroValues> {
        if commands.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
        }
        if sync.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
            std::mem::forget(keep);
            return combine(combine(commands, sync), pop).map(|()| unreachable!("uncertain completion is an error"));
        }
        // A later enqueue failure cannot replace an earlier completed
        // numeric refusal. Only actually enqueued scans, successful
        // status readback and confirmed sync/pop authorize this ordering.
        if status_read {
            self.micro_check_flags(&keep.3, completed_scans)?;
        }
        combine(combine(commands, sync), pop)?;
        self.micro_values()
    }

    fn micro_values(&mut self) -> Result<GrMicroValues> {
        let mixed = decode(self.buffer(6)?)?;
        let inject = decode(self.buffer(7)?)?;
        self.phase = 1;
        Ok(GrMicroValues { mixed, inject })
    }

    /// Per-row kernel arguments and the seven finite scans of every row.
    #[allow(clippy::type_complexity)]
    fn micro_arguments(
        &self,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<(Vec<[Arguments; 6]>, Vec<ffi::MmqResidentArguments>)> {
        let mut arguments = Vec::new();
        arguments.try_reserve_exact(self.tokens).map_err(|_| Error::HostAllocation)?;
        let mut scans = Vec::new();
        scans.try_reserve_exact(self.tokens * 7).map_err(|_| Error::HostAllocation)?;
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
        Ok((arguments, scans))
    }

    /// The six registered GR kernels, in `OPS` order.
    fn micro_kernels(&self) -> Result<Vec<FixedKernel>> {
        let mut result = Vec::new();
        result.try_reserve_exact(6).map_err(|_| Error::HostAllocation)?;
        for operation in OPS {
            result.push(registered(
                self.context,
                &self.context.qwen_kernels,
                qwen_ffi::asset(operation).ok_or(Error::UnsupportedQwenOperation)?,
            )?);
        }
        Ok(result)
    }

    /// Enqueues every row's six kernels, each followed by its finite scan, stopping at the first failure; returns
    /// the enqueue status and the number of scans actually enqueued.
    fn micro_launch(
        &self,
        kernels: &[FixedKernel],
        finite: ffi::FunctionHandle,
        (arguments, scans): (&mut [[Arguments; 6]], &mut [ffi::MmqResidentArguments]),
        mut commands: Result<()>,
    ) -> (Result<()>, usize) {
        let mut completed_scans = 0usize;
        let launch = MicroKernels { kernels, finite };
        for (row, row_args) in arguments.iter_mut().enumerate() {
            for (stage, stage_args) in row_args.iter_mut().enumerate() {
                if commands.is_err() {
                    break;
                }
                let args = (stage_args, &mut *scans);
                commands = self.micro_stage(launch, (row, stage), args, &mut completed_scans);
            }
            if commands.is_err() {
                break;
            }
        }
        (commands, completed_scans)
    }

    /// One kernel of a row and its finite scan (the products stage carries a second scan).
    fn micro_stage(
        &self,
        launch: MicroKernels<'_>,
        (row, stage): (usize, usize),
        (args, scans): (&mut Arguments, &mut [ffi::MmqResidentArguments]),
        completed_scans: &mut usize,
    ) -> Result<()> {
        let MicroKernels { kernels, finite } = launch;
        let mut commands = self.context.driver.api.launch_qwen(kernels[stage].function, OPS[stage], args);
        if commands.is_ok() {
            let scan_stage = if stage == 5 { 6 } else { stage };
            let words = SIZES[[1, 2, 3, 4, 5, 7][stage]] / 4;
            commands =
                self.context.driver.api.launch_mmq_resident(finite, words as u32, &mut scans[row * 7 + scan_stage]);
            *completed_scans += usize::from(commands.is_ok());
        }
        if stage == 4 && commands.is_ok() {
            commands = self.context.driver.api.launch_mmq_resident(finite, 2560, &mut scans[row * 7 + 5]);
            *completed_scans += usize::from(commands.is_ok());
        }
        commands
    }

    /// Reports the first non-zero finite status among the scans that were actually enqueued.
    fn micro_check_flags(&mut self, readback: &[u8], completed_scans: usize) -> Result<()> {
        let mut scan_index = 0usize;
        for row in readback.as_chunks::<32>().0.iter() {
            for (stage, bytes) in row.as_chunks::<4>().0.iter().take(7).enumerate() {
                if scan_index >= completed_scans {
                    break;
                }
                scan_index += 1;
                let flag = u32::from_le_bytes(*bytes);
                if flag & !1 != 0 {
                    self.failed = true;
                    return Err(Error::InvalidDriverValue("GR micro finite status"));
                }
                if flag != 0 {
                    return Err(Error::NonFiniteMmqOutput(STAGES[stage]));
                }
            }
        }
        Ok(())
    }
}
