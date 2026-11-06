//! Moved out of the parent module by STRA-338: impl QsaNativeBatchWorkspace (2), impl Drop_for_QsaNativeBatchWorkspace.

#[allow(unused_imports)]
use super::*;

impl<'ctx> QsaNativeBatchWorkspace<'ctx> {
    #[allow(clippy::too_many_arguments)] // Closed role shapes, not arbitrary GEMM.
    pub(super) fn project(
        &mut self,
        t: usize,
        n: usize,
        k: usize,
        weight: ffi::BufferHandle,
        kind: Option<QsaNativeKind>,
        out_gate: bool,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Box<[f32]>> {
        let blas = ws.blas()?;
        let context = self.context;
        let x = self.handle(1, t * k * 4)?;
        let packed = self.handle(3, t * k * 2)?;
        let high = self.handle(4, t * 2560 * 2)?;
        let low = self.handle(5, t * 2560 * 2)?;
        let y = self.handle(6, t * n * 4)?;
        let scratch = self.handle(0, n * k * 2)?;
        let status = self.handle(7, 12)?;
        let mut pack = KernelArguments::new(vec![
            A::Address(x),
            A::Address(packed),
            A::Address(high),
            A::Address(low),
            A::I64((t * k) as i64),
        ]);
        let mut gate = KernelArguments::new(vec![
            A::Address(x),
            A::Address(self.handle(2, t * 6144 * 4)?),
            A::Address(packed),
            A::I64((t * 6144) as i64),
        ]);
        let mut input_scan = KernelArguments::new(vec![
            A::Address(if kind.is_some() { packed } else { high }),
            A::Address(status),
            A::I64((t * k) as i64),
            A::U32(0),
            A::U32(if kind.is_some() { 0x7c00 } else { 0x7f80 }),
        ]);
        let mut low_scan = KernelArguments::new(vec![
            A::Address(low),
            A::Address(status),
            A::I64((t * k) as i64),
            A::U32(0),
            A::U32(0x7f80),
        ]);
        // Exact pinned generic group32 decoder contract; Root binds the asset.
        let mut dequant = KernelArguments::new(vec![
            A::Address(weight),
            A::I64((k / 256 * kind.map_or(0, QsaNativeKind::block)) as i64),
            A::I64(0),
            A::I64(n as i64),
            A::I64((k / 32) as i64),
            A::Address(scratch),
        ]);
        let mut weight_scan = KernelArguments::new(vec![
            A::Address(scratch),
            A::Address(status),
            A::I64((n * k) as i64),
            A::U32(1),
            A::U32(0x7c00),
        ]);
        let zero = vec![0u8; 12];
        let mut flags = vec![0u8; 12];
        let guard = context.enter()?;
        let operation = (|| {
            context.driver.api.copy_from(status, &zero)?;
            // Pageable legacy H2D/reset must complete before nonblocking vendor stream.
            context.driver.api.synchronize()?;
            let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
            module.launch(
                if out_gate { 1 } else { 0 },
                (t * k).div_ceil(256) as u32,
                256,
                blas.stream(),
                if out_gate { &mut gate } else { &mut pack },
            )?;
            module.launch(2, (t * k).div_ceil(256) as u32, 256, blas.stream(), &mut input_scan)?;
            if kind.is_none() && self.packing == QsaNativePacking::HighAndLow {
                module.launch(2, (t * k).div_ceil(256) as u32, 256, blas.stream(), &mut low_scan)?;
            }
            let [alpha, beta0, beta1] = self.scalars.as_ref();
            if kind.is_some() {
                self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                    kind.ok_or(Error::UnsupportedProjection)?.entry(),
                    (n * k / 32).div_ceil(256) as u32,
                    256,
                    blas.stream(),
                    &mut dequant,
                )?;
                module.launch(2, (n * k).div_ceil(256) as u32, 256, blas.stream(), &mut weight_scan)?;
                blas.gemm_f16(packed, scratch, y, t as i32, n as i32, k as i32, alpha, beta0)?;
            } else {
                blas.gemm_bf16(high, weight, y, t as i32, n as i32, k as i32, alpha, beta0)?;
                if self.packing == QsaNativePacking::HighAndLow {
                    blas.gemm_bf16(low, weight, y, t as i32, n as i32, k as i32, alpha, beta1)?;
                }
            }
            Ok(())
        })();
        let sync = blas.synchronize();
        let read = if sync.is_ok() { context.driver.api.copy_to(status, &mut flags) } else { Ok(()) };
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || read.is_err() || pop.is_err() {
            self.failed = true;
            ws.mark_failed();
            context.poison();
            context.retain_driver();
        }
        if sync.is_err() || read.is_err() || pop.is_err() {
            std::mem::forget((pack, gate, input_scan, low_scan, dequant, weight_scan, zero, flags));
            return combine(combine(combine(operation, sync), read), pop)
                .map(|()| unreachable!("failed drain remains primary"));
        }
        if operation.is_err() {
            // A failed legacy upload may retain pageable staging even when the
            // independent vendor stream drained. Preserve primary and operands.
            std::mem::forget((pack, gate, input_scan, low_scan, dequant, weight_scan, zero, flags));
            return combine(combine(combine(operation, sync), read), pop)
                .map(|()| unreachable!("failed command remains primary"));
        }
        combine(combine(combine(operation, sync), read), pop)?;
        if flags[8..].iter().any(|v| *v != 0) {
            self.failed = true;
            return Err(Error::InvalidDriverValue("QSA native unused finite status"));
        }
        if flags.as_chunks::<4>().0.iter().any(|v| u32::from_le_bytes(*v) > 1) {
            self.failed = true;
            return Err(Error::InvalidDriverValue("QSA native unknown finite status"));
        }
        if flags[..8].iter().any(|v| *v != 0) {
            return Err(Error::NonFiniteMmqOutput("QSA native packed input/weight"));
        }
        self.download(t, n)
    }
    pub fn project_inputs(
        &mut self,
        t: usize,
        mixed: &[f32],
        weights: [&DeviceBuffer<'_>; 5],
        kinds: [QsaNativeKind; 3],
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<QsaNativeProjections> {
        self.admit(t, &weights, ws)?;
        if mixed.len() != t * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if !matches!(kinds[0], QsaNativeKind::Q6K | QsaNativeKind::Iq4Xs)
            || !matches!(kinds[1], QsaNativeKind::Q5K | QsaNativeKind::Q6K)
        {
            return Err(Error::UnsupportedProjection);
        }
        let widths = [512, 512, 12288, 128, 512];
        let mut handles = [self.handle(0, 2)?; 5];
        for i in 0..5 {
            handles[i] = self.weight(weights[i], widths[i], 2560, if i < 3 { Some(kinds[i]) } else { None })?;
        }
        self.upload(1, mixed)?;
        let k = self.project(t, 512, 2560, handles[0], Some(kinds[0]), false, ws)?;
        let v = self.project(t, 512, 2560, handles[1], Some(kinds[1]), false, ws)?;
        let q = self.project(t, 12288, 2560, handles[2], Some(kinds[2]), false, ws)?;
        let index_k = self.project(t, 128, 2560, handles[3], None, false, ws)?;
        let index_q = self.project(t, 512, 2560, handles[4], None, false, ws)?;
        Ok(QsaNativeProjections { k, v, q, index_k, index_q })
    }
    pub fn project_out(
        &mut self,
        t: usize,
        attended: &[f32],
        gates: &[f32],
        weight: &DeviceBuffer<'_>,
        kind: QsaNativeKind,
        ws: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Box<[f32]>> {
        self.admit(t, &[weight], ws)?;
        if attended.len() != t * 6144 || gates.len() != t * 6144 {
            return Err(Error::InvalidQwenShape);
        }
        if !matches!(kind, QsaNativeKind::Q4K | QsaNativeKind::Q6K) {
            return Err(Error::UnsupportedProjection);
        }
        let w = self.weight(weight, 2560, 6144, Some(kind))?;
        self.upload(1, attended)?;
        self.upload(2, gates)?;
        self.project(t, 2560, 6144, w, Some(kind), true, ws)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut result = Ok(());
        for slot in &mut self.buffers {
            if let Some(b) = slot.take() {
                result = combine(result, b.release());
            }
        }
        let guard = self.context.enter();
        if let Ok(guard) = guard {
            if !self.context.is_poisoned() {
                if let Some(m) = self.module.take() {
                    result = combine(result, m.close());
                }
                if let Some(m) = self.dequant.take() {
                    result = combine(result, m.close());
                }
            } else {
                if let Some(m) = self.module.take() {
                    std::mem::forget(m);
                }
                if let Some(m) = self.dequant.take() {
                    std::mem::forget(m);
                }
            }
            result = combine(result, guard.finish());
        } else {
            if let Some(m) = self.module.take() {
                std::mem::forget(m);
            }
            if let Some(m) = self.dequant.take() {
                std::mem::forget(m);
            }
            result = combine(result, Err(Error::ContextPoisoned));
        }
        result
    }
}
impl Drop for QsaNativeBatchWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
