//! Moved out of the parent module by STRA-338: impl GrMicrobatchRead (2).

#[allow(unused_imports)]
use super::*;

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
        let kernels = match self.micro_kernels() {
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
        let commands = self.context.driver.api.copy_from(status, &zero);
        let initialized = commands.is_ok();
        let (commands, completed_scans) = self.micro_launch(&kernels, finite, (&mut arguments, &mut scans), commands);
        let read_status = if initialized { self.context.driver.api.copy_to(status, &mut readback) } else { Ok(()) };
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
                self.micro_check_flags(&readback, completed_scans)?;
            }
            combine(combine(commands, sync), pop)?;
            let mixed = decode(self.buffer(6)?)?;
            let inject = decode(self.buffer(7)?)?;
            self.phase = 1;
            return Ok(GrMicroValues { mixed, inject });
        }
        combine(combine(commands, sync), pop).map(|()| unreachable!("uncertain completion is an error"))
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
        for (row, row_args) in arguments.iter_mut().enumerate() {
            for stage in 0..6 {
                if commands.is_err() {
                    break;
                }
                commands =
                    self.context.driver.api.launch_qwen(kernels[stage].function, OPS[stage], &mut row_args[stage]);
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
                    commands = self.context.driver.api.launch_mmq_resident(finite, 2560, &mut scans[row * 7 + 5]);
                    if commands.is_ok() {
                        completed_scans += 1;
                    }
                }
            }
            if commands.is_err() {
                break;
            }
        }
        (commands, completed_scans)
    }

    /// Reports the first non-zero finite status among the scans that were actually enqueued.
    fn micro_check_flags(&mut self, readback: &[u8], completed_scans: usize) -> Result<()> {
        let mut scan_index = 0usize;
        for row in readback.chunks_exact(32) {
            for (stage, bytes) in row.chunks_exact(4).take(7).enumerate() {
                if scan_index >= completed_scans {
                    break;
                }
                scan_index += 1;
                let flag = u32::from_le_bytes(bytes.try_into().map_err(|_| Error::InvalidQwenShape)?);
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
