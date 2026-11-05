//! Moved out of the parent module by STRA-338: impl GrNativeBatch (2).

#[allow(unused_imports)]
use super::*;


impl<'ctx> GrNativeBatch<'ctx> {
    #[allow(clippy::too_many_arguments)] // One complete retained command/drain ownership set.
    pub(in super::super) fn finish(
        &mut self,
        blas: &Blas,
        commands: Result<()>,
        eligible: [bool; 8],
        mut zero: Vec<u8>,
        mut arguments: Vec<KernelArguments>,
        mut readback: Vec<u8>,
        guard: CurrentGuard<'_, 'ctx>,
    ) -> Result<()> {
        let sync = blas.synchronize();
        let status = if sync.is_ok() {
            self.buffers[14]
                .as_ref()
                .and_then(|buffer| buffer.handle)
                .ok_or(Error::ContextPoisoned)
                .and_then(|handle| self.context.driver.api.copy_to(handle, &mut readback))
        } else {
            Ok(())
        };
        let pop = guard.finish();
        if commands.is_err() || sync.is_err() || status.is_err() || pop.is_err() {
            self.failed = true;
            self.context.poison();
            self.context.retain_driver();
        }
        if sync.is_err() || status.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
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
            for stage in [0usize, 1, 2, 3, 6, 4, 5, 7] {
                if !eligible[stage] {
                    continue;
                }
                for row in readback.chunks_exact(32) {
                    let flag = u32::from_le_bytes(
                        row[stage * 4..stage * 4 + 4]
                            .try_into()
                            .map_err(|_| Error::InvalidQwenShape)?,
                    );
                    if flag & !1 != 0 {
                        self.failed = true;
                        return Err(Error::InvalidDriverValue("GR native unknown finite status"));
                    }
                    if flag != 0 {
                        return Err(Error::NonFiniteMmqOutput(if stage == 7 {
                            "GR native candidate"
                        } else {
                            STAGES[stage]
                        }));
                    }
                }
            }
        }
        // Owned host ABI/staging cannot die before actual stream drain+pop.
        arguments.clear();
        zero.clear();
        combine(combine(combine(commands, sync), status), pop)
    }
    pub fn read(
        &mut self,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<super::super::super::gr_batch_read::GrMicroValues> {
        if self.phase != 0 || !epsilon.is_finite() || epsilon < 0.0 {
            return Err(Error::InvalidQwenShape);
        }
        workspace.validate_context(self.context)?;
        self.validate(&weights)?;
        for (i, buffer) in self.buffers.iter().flatten().enumerate() {
            workspace.reject_alias(self.handle(i)?, buffer.bytes)?;
        }
        let blas = workspace.blas()?;
        let mut w = [self.handle(0)?; 4];
        for (i, size) in [40960, 6553600, 6553600, 81920].into_iter().enumerate() {
            if weights[i].len() != size {
                return Err(Error::InvalidQwenShape);
            }
            w[i] = weights[i].handle.ok_or(Error::ContextPoisoned)?;
            w[i].validate_projection_extent(size, if i == 0 { 4 } else { 2 })?;
            workspace.reject_alias(w[i], size)?;
        }
        let t = self.tokens as i64;
        let flags = self.handle(14)?;
        let mut args = vec![
            Self::args(vec![
                A::Address(self.handle(0)?),
                A::Address(w[0]),
                A::F32(epsilon),
                A::Address(self.handle(1)?),
                A::Address(self.handle(2)?),
                self.low(3)?,
            ]),
            Self::args(vec![
                A::Address(self.handle(0)?),
                A::Address(self.handle(1)?),
                A::Address(w[0]),
                A::Address(flags),
                A::I64(t),
            ]),
            self.scan(4, 320, 1)?,
            Self::args(vec![
                A::Address(self.handle(4)?),
                A::Address(self.handle(5)?),
                self.low(6)?,
                A::I64(t * 320),
            ]),
            Self::args(vec![
                A::Address(self.handle(4)?),
                A::Address(flags),
                A::I64(t),
            ]),
            self.scan(7, 10240, 3)?,
            self.scan(12, 4, 6)?,
            Self::args(vec![
                A::Address(self.handle(0)?),
                A::Address(self.handle(1)?),
                A::Address(w[0]),
                A::Address(self.handle(7)?),
                A::Address(self.handle(8)?),
                A::Address(self.handle(9)?),
                A::I64(t),
                A::Address(self.handle(11)?),
                self.low(10)?,
            ]),
            Self::args(vec![
                A::Address(self.handle(0)?),
                A::Address(self.handle(1)?),
                A::Address(w[0]),
                A::Address(self.handle(7)?),
                A::Address(flags),
                A::I64(t),
            ]),
            self.scan(8, 2560, 5)?,
        ];
        let scalars = self.scalars.as_ref().ok_or(Error::ContextPoisoned)?;
        let alpha = &scalars[0];
        let beta0 = &scalars[1];
        let beta1 = &scalars[2];
        let zero = vec![0u8; 32 * self.tokens];
        let readback = vec![0u8; 32 * self.tokens];
        let context = self.context;
        let guard = context.enter()?;
        let mut eligible = [false; 8];
        let commands = (|| {
            self.context.driver.api.copy_from(flags, &zero)?;
            // The private vendor stream is NON_BLOCKING: drain all actual
            // legacy uploads/reset before any stream consumer is enqueued.
            self.context.driver.api.synchronize()?;
            // Original gr_norm_rs block topology T*HC blocks, 256 threads.
            self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                0,
                (self.tokens * 4) as u32,
                256,
                blas.stream(),
                &mut args[0],
            )?;
            self.launch(blas, 5, self.tokens * 10240, &mut args[1])?;
            eligible[0] = true;
            self.gemm(blas, 2, 3, w[1], 4, 320, 10240, alpha, beta0, beta1)?;
            self.launch(blas, 4, self.tokens * 320, &mut args[2])?;
            eligible[1] = true;
            self.launch(blas, 1, self.tokens * 320, &mut args[3])?;
            self.launch(blas, 6, self.tokens * 320, &mut args[4])?;
            eligible[2] = true;
            self.gemm(blas, 5, 6, w[2], 7, 10240, 320, alpha, beta0, beta1)?;
            self.launch(blas, 4, self.tokens * 10240, &mut args[5])?;
            eligible[3] = true;
            // Literal Original executes inject GEMM BEFORE gr_mix_r.
            self.gemm(blas, 2, 3, w[3], 12, 4, 10240, alpha, beta0, beta1)?;
            self.launch(blas, 4, self.tokens * 4, &mut args[6])?;
            eligible[6] = true;
            self.launch(blas, 2, self.tokens * 2560, &mut args[7])?;
            self.launch(blas, 7, self.tokens * 10240, &mut args[8])?;
            eligible[4] = true;
            self.launch(blas, 4, self.tokens * 2560, &mut args[9])?;
            eligible[5] = true;
            Ok(())
        })();
        self.finish(blas, commands, eligible, zero, args, readback, guard)?;
        let mixed = decode(self.buffer(8)?)?;
        let inject = decode(self.buffer(12)?)?;
        self.phase = 1;
        Ok(super::super::super::gr_batch_read::GrMicroValues { mixed, inject })
    }
}
