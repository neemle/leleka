//! Native GR read: builds the kernel arguments and command list in the literal Original order, drains the vendor
//! stream, reads the finite status words back and settles them (a failed drain or pop poisons the context).

use super::native_gemm_launch::GemmRoles;
use super::{
    A, Blas, CurrentGuard, DeviceBuffer, Error, GrNativeBatch, KernelArguments, NativeBatchWorkspace, Result, STAGES,
    combine, decode, ffi,
};
use crate::ple_batch_ffi::LinearLaunch;

/// The retained host ABI and staging of one drain: the eligible stages, the zeroed status words, the kernel
/// arguments and the status readback.
pub(in super::super) struct NativeDrain {
    pub(in super::super) eligible: [bool; 8],
    pub(in super::super) zero: Vec<u8>,
    pub(in super::super) arguments: Vec<KernelArguments>,
    pub(in super::super) readback: Vec<u8>,
}

impl<'ctx> GrNativeBatch<'ctx> {
    pub(in super::super) fn finish(
        &mut self,
        blas: &Blas,
        commands: Result<()>,
        drain: NativeDrain,
        guard: CurrentGuard<'_, 'ctx>,
    ) -> Result<()> {
        let NativeDrain { eligible, zero, arguments, mut readback } = drain;
        let sync = blas.synchronize();
        let status = self.native_status(sync.is_ok(), &mut readback);
        let pop = guard.finish();
        self.native_settle((commands, sync, status, pop), (arguments, zero, readback), eligible)
    }

    /// Reads the status words back once the vendor stream drained.
    fn native_status(&self, drained: bool, readback: &mut [u8]) -> Result<()> {
        if !drained {
            return Ok(());
        }
        let handle = self.buffers[14].as_ref().and_then(|buffer| buffer.handle).ok_or(Error::ContextPoisoned)?;
        self.context.driver.api.copy_to(handle, readback)
    }

    /// Poisons on any failure; a failed drain, readback or pop leaks the owned host ABI; otherwise the finite
    /// statuses of the enqueued stages are checked before any enqueue error is reported.
    fn native_settle(
        &mut self,
        (commands, sync, status, pop): (Result<()>, Result<()>, Result<()>, Result<()>),
        (mut arguments, mut zero, readback): (Vec<KernelArguments>, Vec<u8>, Vec<u8>),
        eligible: [bool; 8],
    ) -> Result<()> {
        self.native_fail(&commands, [&sync, &status, &pop]);
        if sync.is_err() || status.is_err() || pop.is_err() {
            std::mem::forget((arguments, zero, readback));
            return combine(combine(combine(commands, sync), status), pop);
        }
        if commands.is_err() {
            // A failed upload/fence may still own host staging; conservatively
            // retain every command operand even when vendor drain succeeded.
            std::mem::forget(std::mem::take(&mut arguments));
            std::mem::forget(std::mem::take(&mut zero));
        }
        if status.is_ok() {
            self.native_check_flags(&readback, eligible)?;
        }
        // Owned host ABI/staging cannot die before actual stream drain+pop.
        arguments.clear();
        zero.clear();
        combine(combine(combine(commands, sync), status), pop)
    }

    /// Any failure fails the batch; a failed drain, readback or pop also poisons the context.
    fn native_fail(&mut self, commands: &Result<()>, drain: [&Result<()>; 3]) {
        if commands.is_err() || drain.iter().any(|r| r.is_err()) {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        if drain.iter().any(|r| r.is_err()) {
            self.context.poison();
            self.context.retain_driver();
        }
    }

    fn native_check_flags(&mut self, readback: &[u8], eligible: [bool; 8]) -> Result<()> {
        for stage in [0usize, 1, 2, 3, 6, 4, 5, 7] {
            if !eligible[stage] {
                continue;
            }
            for row in readback.as_chunks::<32>().0.iter() {
                let flag =
                    u32::from_le_bytes(row[stage * 4..stage * 4 + 4].try_into().map_err(|_| Error::InvalidQwenShape)?);
                if flag & !1 != 0 {
                    self.failed = true;
                    return Err(Error::InvalidDriverValue("GR native unknown finite status"));
                }
                if flag != 0 {
                    let name = if stage == 7 { "GR native candidate" } else { STAGES[stage] };
                    return Err(Error::NonFiniteMmqOutput(name));
                }
            }
        }
        Ok(())
    }
    pub fn read(
        &mut self,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<super::super::super::gr_batch_read::GrMicroValues> {
        self.native_admit(weights, epsilon, workspace)?;
        let blas = workspace.blas()?;
        let w = self.native_weights(weights, workspace)?;
        let flags = self.handle(14)?;
        let mut args = Vec::with_capacity(10);
        self.push_norm_args(&mut args, w[0], flags, epsilon)?;
        self.push_mix_args(&mut args, w[0], flags)?;
        let scalars = self.scalars.as_ref().ok_or(Error::ContextPoisoned)?;
        let zero = vec![0u8; 32 * self.tokens];
        let readback = vec![0u8; 32 * self.tokens];
        let context = self.context;
        let guard = context.enter()?;
        let mut eligible = [false; 8];
        let commands = self.native_commands(blas, (w, flags, scalars), (&zero, &mut args, &mut eligible));
        self.finish(blas, commands, NativeDrain { eligible, zero, arguments: args, readback }, guard)?;
        self.native_values()
    }

    fn native_values(&mut self) -> Result<super::super::super::gr_batch_read::GrMicroValues> {
        let mixed = decode(self.buffer(8)?)?;
        let inject = decode(self.buffer(12)?)?;
        self.phase = 1;
        Ok(super::super::super::gr_batch_read::GrMicroValues { mixed, inject })
    }

    fn native_admit(
        &self,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
        workspace: &NativeBatchWorkspace<'ctx>,
    ) -> Result<()> {
        if self.phase != 0 || !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        workspace.validate_context(self.context)?;
        self.validate(&weights)?;
        for (i, buffer) in self.buffers.iter().flatten().enumerate() {
            workspace.reject_alias(self.handle(i)?, buffer.bytes)?;
        }
        Ok(())
    }

    /// The four weight handles, checked for size, extent and overlap with the workspace.
    fn native_weights(
        &self,
        weights: [&DeviceBuffer<'_>; 4],
        workspace: &NativeBatchWorkspace<'ctx>,
    ) -> Result<[ffi::BufferHandle; 4]> {
        let mut w = [self.handle(0)?; 4];
        for (i, size) in [40960, 6553600, 6553600, 81920].into_iter().enumerate() {
            if weights[i].len() != size {
                return Err(Error::InvalidQwenShape);
            }
            w[i] = weights[i].handle.ok_or(Error::ContextPoisoned)?;
            w[i].validate_projection_extent(size, if i == 0 { 4 } else { 2 })?;
            workspace.reject_alias(w[i], size)?;
        }
        Ok(w)
    }

    /// Arguments of the norm, its finite scan, the low-precision conversion and the products (slots 0..=4).
    fn push_norm_args(
        &self,
        args: &mut Vec<KernelArguments>,
        w0: ffi::BufferHandle,
        flags: ffi::BufferHandle,
        epsilon: f32,
    ) -> Result<()> {
        let t = self.tokens as i64;
        args.push(Self::args(vec![
            A::Address(self.handle(0)?),
            A::Address(w0),
            A::F32(epsilon),
            A::Address(self.handle(1)?),
            A::Address(self.handle(2)?),
            self.low(3)?,
        ]));
        args.push(Self::args(vec![
            A::Address(self.handle(0)?),
            A::Address(self.handle(1)?),
            A::Address(w0),
            A::Address(flags),
            A::I64(t),
        ]));
        args.push(self.scan(4, 320, 1)?);
        self.push_product_args(args, flags)
    }

    /// Arguments of the products conversion and its finite flag kernel.
    fn push_product_args(&self, args: &mut Vec<KernelArguments>, flags: ffi::BufferHandle) -> Result<()> {
        let t = self.tokens as i64;
        args.push(Self::args(vec![
            A::Address(self.handle(4)?),
            A::Address(self.handle(5)?),
            self.low(6)?,
            A::I64(t * 320),
        ]));
        args.push(Self::args(vec![A::Address(self.handle(4)?), A::Address(flags), A::I64(t)]));
        Ok(())
    }

    /// Arguments of the activation scans, the mix and the inject kernels (slots 5..=9).
    fn push_mix_args(
        &self,
        args: &mut Vec<KernelArguments>,
        w0: ffi::BufferHandle,
        flags: ffi::BufferHandle,
    ) -> Result<()> {
        let t = self.tokens as i64;
        args.push(self.scan(7, 10240, 3)?);
        args.push(self.scan(12, 4, 6)?);
        self.push_mix_kernel_args(args, w0, flags)
    }

    /// Arguments of the mix kernel; the inject arguments follow.
    fn push_mix_kernel_args(
        &self,
        args: &mut Vec<KernelArguments>,
        w0: ffi::BufferHandle,
        flags: ffi::BufferHandle,
    ) -> Result<()> {
        let t = self.tokens as i64;
        args.push(Self::args(vec![
            A::Address(self.handle(0)?),
            A::Address(self.handle(1)?),
            A::Address(w0),
            A::Address(self.handle(7)?),
            A::Address(self.handle(8)?),
            A::Address(self.handle(9)?),
            A::I64(t),
            A::Address(self.handle(11)?),
            self.low(10)?,
        ]));
        self.push_inject_args(args, w0, flags)
    }

    /// Arguments of the inject kernel and the scan of the mixed state.
    fn push_inject_args(
        &self,
        args: &mut Vec<KernelArguments>,
        w0: ffi::BufferHandle,
        flags: ffi::BufferHandle,
    ) -> Result<()> {
        let t = self.tokens as i64;
        args.push(Self::args(vec![
            A::Address(self.handle(0)?),
            A::Address(self.handle(1)?),
            A::Address(w0),
            A::Address(self.handle(7)?),
            A::Address(flags),
            A::I64(t),
        ]));
        args.push(self.scan(8, 2560, 5)?);
        Ok(())
    }

    /// Resets the flags, then enqueues the GR kernels and GEMMs in the literal Original order; `eligible[i]`
    /// records which stages were enqueued.
    fn native_commands(
        &self,
        blas: &Blas,
        (w, flags, scalars): ([ffi::BufferHandle; 4], ffi::BufferHandle, &[f32; 3]),
        (zero, args, eligible): (&[u8], &mut [KernelArguments], &mut [bool; 8]),
    ) -> Result<()> {
        self.native_commands_head(blas, (w, flags, scalars), (zero, &mut *args, &mut *eligible))?;
        self.native_commands_tail(blas, (w, scalars), (args, eligible))
    }

    /// The flag reset, the norm and the first GEMM with its guards (stages 0..=2).
    fn native_commands_head(
        &self,
        blas: &Blas,
        (w, flags, scalars): ([ffi::BufferHandle; 4], ffi::BufferHandle, &[f32; 3]),
        (zero, args, eligible): (&[u8], &mut [KernelArguments], &mut [bool; 8]),
    ) -> Result<()> {
        self.context.driver.api.copy_from(flags, zero)?;
        // The private vendor stream is NON_BLOCKING: drain all actual
        // legacy uploads/reset before any stream consumer is enqueued.
        self.context.driver.api.synchronize()?;
        // Original gr_norm_rs block topology T*HC blocks, 256 threads.
        self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
            0,
            LinearLaunch::new((self.tokens * 4) as u32, 256, blas.stream()),
            &mut args[0],
        )?;
        self.launch(blas, 5, self.tokens * 10240, &mut args[1])?;
        eligible[0] = true;
        self.gemm(blas, GemmRoles { input: 2, low: 3, weight: w[1], output: 4, n: 320, k: 10240 }, scalars)?;
        self.launch(blas, 4, self.tokens * 320, &mut args[2])?;
        eligible[1] = true;
        self.launch(blas, 1, self.tokens * 320, &mut args[3])?;
        self.launch(blas, 6, self.tokens * 320, &mut args[4])?;
        eligible[2] = true;
        Ok(())
    }

    /// The remaining GEMMs and kernels (stages 3..=6) in the literal Original order.
    fn native_commands_tail(
        &self,
        blas: &Blas,
        (w, scalars): ([ffi::BufferHandle; 4], &[f32; 3]),
        (args, eligible): (&mut [KernelArguments], &mut [bool; 8]),
    ) -> Result<()> {
        self.gemm(blas, GemmRoles { input: 5, low: 6, weight: w[2], output: 7, n: 10240, k: 320 }, scalars)?;
        self.launch(blas, 4, self.tokens * 10240, &mut args[5])?;
        eligible[3] = true;
        // Literal Original executes inject GEMM BEFORE gr_mix_r.
        self.gemm(blas, GemmRoles { input: 2, low: 3, weight: w[3], output: 12, n: 4, k: 10240 }, scalars)?;
        self.launch(blas, 4, self.tokens * 4, &mut args[6])?;
        eligible[6] = true;
        self.launch(blas, 2, self.tokens * 2560, &mut args[7])?;
        self.launch(blas, 7, self.tokens * 10240, &mut args[8])?;
        eligible[4] = true;
        self.launch(blas, 4, self.tokens * 2560, &mut args[9])?;
        eligible[5] = true;
        Ok(())
    }
}
