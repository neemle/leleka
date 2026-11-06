//! Moved out of the parent module by STRA-338: impl OriginalQsaPromptDevice (2).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalQsaPromptDevice<'ctx> {
    pub(super) fn project(
        &mut self,
        read: &OriginalDeviceGrRead<'_, '_, '_>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        weight: ffi::BufferHandle,
        kind: Option<QsaNativeKind>,
        n: usize,
        k: usize,
        x: ffi::BufferHandle,
        output: ffi::BufferHandle,
    ) -> Result<()> {
        let t = read.rows();
        let status = self.index.as_ref().ok_or(Error::ContextPoisoned)?.handle(10, 64)?;
        let scratch = self.own(self.scratch.as_ref().ok_or(Error::ContextPoisoned)?, SCRATCH, 4)?.checked_subspan(
            SCRATCH,
            0,
            n * k * 2,
        )?;
        // element-parallel dequantization of prefill_stage.cu (same FP16 bits) unless LELEKA_PREFILL_FAST_DEQUANT=0
        let fast = crate::prefill_stage::fast_dequant();
        let mut dequant = if fast {
            KernelArguments::new(vec![
                B::Address(weight),
                B::I64((k / 256 * kind.map_or(0, native_block)) as i64),
                B::I64((n * k) as i64),
                B::I64((k / 32) as i64),
                B::Address(scratch),
            ])
        } else {
            KernelArguments::new(vec![
                B::Address(weight),
                B::I64((k / 256 * kind.map_or(0, native_block)) as i64),
                B::I64(0),
                B::I64(n as i64),
                B::I64((k / 32) as i64),
                B::Address(scratch),
            ])
        };
        let mut input = KernelArguments::new(vec![
            B::Address(x),
            B::Address(status),
            B::I64((t * k) as i64),
            B::U32(0),
            B::U32(if kind.is_some() { 0x7c00 } else { 0x7f80 }),
        ]);
        let lower = if self.packing == QsaNativePacking::HighAndLow && kind.is_none() {
            Some(common(read, S::MixedLow, 5120)?)
        } else {
            None
        };
        let mut low = lower.map(|h| {
            KernelArguments::new(vec![
                B::Address(h),
                B::Address(status),
                B::I64((t * k) as i64),
                B::U32(0),
                B::U32(0x7f80),
            ])
        });
        let mut weight_scan = KernelArguments::new(vec![
            B::Address(scratch),
            B::Address(status),
            B::I64((n * k) as i64),
            B::U32(1),
            B::U32(0x7c00),
        ]);
        let mut scan = Arguments::new(vec![A::Address(output), A::I64((t * n) as i64), A::Address(status), A::U32(2)])?;
        let zero = [0u8; 64];
        let mut flags = [0u8; 64];
        let context = self.context;
        let blas = ws.blas()?;
        let guard = context.enter().map_err(|e| {
            context.poison();
            context.retain_driver();
            e
        })?;
        let op = (|| -> Result<()> {
            context.driver.api.copy_from(status, &zero)?;
            context.driver.api.synchronize()?;
            self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                2,
                (t * k).div_ceil(256) as u32,
                256,
                blas.stream(),
                &mut input,
            )?;
            if let Some(args) = &mut low {
                self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                    2,
                    (t * k).div_ceil(256) as u32,
                    256,
                    blas.stream(),
                    args,
                )?;
            }
            if let Some(kind) = kind {
                if fast {
                    self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                        crate::prefill_stage::DEQUANT_FIRST
                            + match kind {
                                QsaNativeKind::Q4K => 1,
                                QsaNativeKind::Q5K => 2,
                                QsaNativeKind::Q6K => 3,
                                QsaNativeKind::Iq4Xs => 5,
                            },
                        (n * k).div_ceil(256) as u32,
                        256,
                        blas.stream(),
                        &mut dequant,
                    )?;
                } else {
                    self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                        native_entry(kind),
                        (n * k / 32).div_ceil(256) as u32,
                        256,
                        blas.stream(),
                        &mut dequant,
                    )?;
                }
                self.pack.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                    2,
                    (n * k).div_ceil(256) as u32,
                    256,
                    blas.stream(),
                    &mut weight_scan,
                )?;
                blas.gemm_f16(x, scratch, output, t as i32, n as i32, k as i32, &1., &0.)?;
            } else {
                blas.gemm_bf16(x, weight, output, t as i32, n as i32, k as i32, &1., &0.)?;
                if let Some(lower) = lower {
                    blas.gemm_bf16(lower, weight, output, t as i32, n as i32, k as i32, &1., &1.)?;
                }
            }
            self.index.as_ref().and_then(|i| i.module.as_ref()).ok_or(Error::ContextPoisoned)?.launch(
                Launch::Scan((t * n) as u32),
                blas.stream(),
                &mut scan,
            )?;
            Ok(())
        })();
        let sync = blas.synchronize();
        let copy = if sync.is_ok() { context.driver.api.copy_to(status, &mut flags) } else { Ok(()) };
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        if op.is_err() || sync.is_err() || copy.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            context.poison();
            context.retain_driver()
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((dequant, input, low, weight_scan, scan));
        }
        let result = combine(combine(combine(combine(op, sync), copy), all), pop);
        if result.is_err() {
            ws.mark_failed();
            return result;
        }
        for word in flags.as_chunks::<4>().0 {
            if u32::from_le_bytes(*word) > 1 {
                self.failed = true;
                context.poison();
                context.retain_driver();
                return Err(Error::InvalidDriverValue("QSA projection status"));
            }
        }
        if flags[12..].iter().any(|x| *x != 0) {
            self.failed = true;
            context.poison();
            context.retain_driver();
            return Err(Error::InvalidDriverValue("QSA unused status"));
        }
        if flags[..12].iter().any(|x| *x != 0) {
            return Err(Error::NonFiniteMmqOutput("QSA native projection"));
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'lease, 'arena, 'loan>(
        &'lease mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        ws: &mut NativeBatchWorkspace<'ctx>,
        p0: u32,
        pooled: &[f32],
        tail: &[f32],
        dead: &[f32],
        weights: OriginalQsaPromptWeights<'_, 'ctx>,
    ) -> Result<OriginalQsaDeviceSelection<'lease, 'arena, 'loan, 'ctx>> {
        let t = read.rows();
        let p = p0 as usize;
        if p.checked_add(t).is_none_or(|end| end > crate::serving_context::geometry().cells())
            || pooled.len() != p / 4 * 128
            || tail.len() != 384
            || dead.len() != 128
        {
            return Err(Error::InvalidQwenShape);
        }
        if pooled.iter().chain(tail).chain(dead).any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("QSA prior"));
        }
        let (w, gamma) = self.admit(&read, &weights, ws)?;
        let half = common(&read, S::MixedHalf, 5120)?;
        let high = common(&read, S::MixedHigh, 5120)?;
        for (i, name, n) in [(0, "Kc", 512), (1, "Vc", 512), (2, "Qf", 12288), (3, "idx_raw", 128), (4, "q_idx", 512)] {
            self.project(
                &read,
                ws,
                w[i],
                if i < 3 { Some(weights.kinds[i]) } else { None },
                n,
                2560,
                if i < 3 { half } else { high },
                arena_span(&read, name, n * 4)?,
            )?;
        }
        let steps = self
            .own(self.steps.as_ref().ok_or(Error::ContextPoisoned)?, self.capacity * 16, 4)?
            .checked_subspan(self.capacity * 16, 0, t * 16)?;
        let out = [
            arena_span(&read, "Kc", 2048)?,
            arena_span(&read, "Vc", 2048)?,
            arena_span(&read, "q", 24576)?,
            arena_span(&read, "sel_ids", CAP * 4)?,
            steps,
        ];
        let raw = arena_span(&read, "idx_raw", 512)?;
        let qfull = arena_span(&read, "Qf", 49152)?;
        let iq = arena_span(&read, "q_idx", 2048)?;
        let index = self.index.as_mut().ok_or(Error::ContextPoisoned)?;
        index.run_original_arena(p0, t as u32, pooled, tail, dead, raw, qfull, iq, gamma, out, ws, false)?;
        let state = index.final_state_original_arena(p, t, tail, raw)?;
        Ok(OriginalQsaDeviceSelection { owner: self, read, p0, state })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
