//! Explicit Original Strata whole-T GR norm/BF16 GEMM/mix/write owner.
//! No MMVF substitution and no env inference. Root-sealed asset required.
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, Blas, KernelArguments, KernelModule};
use crate::{CurrentGuard, NativeBatchWorkspace};
use std::ffi::CStr;

const PTX: &[u8] = concat!(include_str!("gr_native_batch.ptx"), "\0").as_bytes();
const ENTRIES: &[&CStr] = &[
    c"gr_norm_rs_kernel",
    c"gr_silu_kernel",
    c"gr_mix_r_kernel",
    c"gr_write_kernel",
    c"gr_scan",
    c"gr_norm_scan",
    c"gr_silu_scan",
    c"gr_product_scan",
];
// Every active span is a whole owner; optional low operands have genuine
// storage but are passed as NULL in HighOnly to preserve Original arithmetic.
const BYTES: [usize; 15] = [
    40960, 16, 20480, 20480, 1280, 640, 640, 40960, 10240, 5120, 5120, 5120, 16, 10240, 32,
];
const RESERVE: usize = 128 * 1024 * 1024;
const STAGES: [&str; 7] = [
    "GR native norm",
    "GR native down",
    "GR native silu",
    "GR native up",
    "GR native products",
    "GR native mixed",
    "GR native inject",
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrNativeProfile {
    HighOnly,
    HighAndLow,
}

pub struct GrNativeBatch<'ctx> {
    context: &'ctx Context<'ctx>,
    tokens: usize,
    profile: GrNativeProfile,
    buffers: [Option<DeviceBuffer<'ctx>>; 15],
    module: Option<KernelModule>,
    scalars: Option<Box<[f32; 3]>>,
    phase: u8,
    failed: bool,
}
impl Context<'_> {
    pub fn gr_native_batch(
        &self,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
    ) -> Result<GrNativeBatch<'_>> {
        GrNativeBatch::new(self, tokens, streams, profile)
    }
    pub fn gr_native_prompt_batch(
        &self,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
    ) -> Result<GrNativeBatch<'_>> {
        GrNativeBatch::new_bounded(self, tokens, streams, profile, 8192)
    }
}
fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)
        .map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    Ok(bytes)
}
fn decode(buffer: &DeviceBuffer<'_>) -> Result<Box<[f32]>> {
    let bytes = buffer.copy_to_owned(buffer.len())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x)),
    );
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFiniteMmqOutput("GR native canonical"));
    }
    Ok(values.into_boxed_slice())
}
impl<'ctx> GrNativeBatch<'ctx> {
    pub fn prompt_device_bytes(tokens: usize) -> Result<usize> {
        if !(1..=8192).contains(&tokens) {
            return Err(Error::InvalidQwenShape);
        }
        BYTES.iter().try_fold(0usize, |sum, n| {
            sum.checked_add(n * tokens).ok_or(Error::BudgetExceeded)
        })
    }
    fn new(
        context: &'ctx Context<'ctx>,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
    ) -> Result<Self> {
        Self::new_bounded(context, tokens, streams, profile, 64)
    }
    fn new_bounded(
        context: &'ctx Context<'ctx>,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
        limit: usize,
    ) -> Result<Self> {
        if !(1..=limit).contains(&tokens) || streams.len() != tokens * 10240 {
            return Err(Error::InvalidQwenShape);
        }
        if streams.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro input finite"));
        }
        // Explicit unsealed source-only placeholder is never a CUDA producer.
        if PTX.starts_with(b"// UNSEALED") {
            return Err(Error::InvalidDriverValue("GR native asset unsealed"));
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let bank = BYTES.iter().try_fold(0usize, |n, x| {
            n.checked_add(x * tokens).ok_or(Error::BudgetExceeded)
        })?;
        let required = bank.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            tokens,
            profile,
            buffers: std::array::from_fn(|_| None),
            module: None,
            scalars: Some(Box::new([1., 0., 1.])),
            phase: 0,
            failed: false,
        };
        let attempted = (|| {
            for (i, n) in BYTES.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(n * tokens)?);
            }
            let guard = context.enter()?;
            let loaded = (|| {
                owner.module = Some(KernelModule::load(PTX, ENTRIES)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver();
            }
            combine(loaded, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            owner.buffers[0]
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .copy_from_owned(encode(streams)?)?;
            Ok(())
        })();
        if let Err(primary) = attempted {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers
            .get(i)
            .and_then(Option::as_ref)
            .ok_or(Error::ContextPoisoned)
    }
    fn handle(&self, i: usize) -> Result<ffi::BufferHandle> {
        let b = self.buffer(i)?;
        let bytes = BYTES.get(i).ok_or(Error::InvalidQwenShape)? * self.tokens;
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.len() != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = b.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, 256)?;
        Ok(handle)
    }
    fn validate(&self, weights: &[&DeviceBuffer<'_>]) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        for (i, b) in self.buffers.iter().enumerate() {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            let h = self.handle(i)?;
            for prior in self.buffers[..i].iter().flatten() {
                if h.overlaps(
                    b.bytes,
                    prior.handle.ok_or(Error::ContextPoisoned)?,
                    prior.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for w in weights {
                if !std::ptr::eq(self.context, w.context) {
                    return Err(Error::ContextMismatch);
                }
                if h.overlaps(b.bytes, w.handle.ok_or(Error::ContextPoisoned)?, w.bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(())
    }
    fn low(&self, slot: usize) -> Result<A> {
        if self.profile == GrNativeProfile::HighOnly {
            Ok(A::NullAddress)
        } else {
            Ok(A::Address(self.handle(slot)?))
        }
    }
    fn args(values: Vec<A>) -> KernelArguments {
        KernelArguments::new(values)
    }
    fn scan(&self, slot: usize, width: usize, stage: u32) -> Result<KernelArguments> {
        Ok(Self::args(vec![
            A::Address(self.handle(slot)?),
            A::Address(self.handle(14)?),
            A::I64(width as i64),
            A::I64(self.tokens as i64),
            A::U32(stage),
        ]))
    }
    fn launch(
        &self,
        blas: &Blas,
        index: usize,
        count: usize,
        args: &mut KernelArguments,
    ) -> Result<()> {
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let stream = blas.stream();
        module.launch(index, count.div_ceil(256) as u32, 256, stream, args)
    }
    #[allow(clippy::too_many_arguments)] // Fixed Original GEMM roles and owned alpha/beta ABI.
    fn gemm(
        &self,
        blas: &Blas,
        input: usize,
        low: usize,
        weight: ffi::BufferHandle,
        output: usize,
        n: i32,
        k: i32,
        alpha: &f32,
        beta0: &f32,
        beta1: &f32,
    ) -> Result<()> {
        blas.gemm_bf16(
            self.handle(input)?,
            weight,
            self.handle(output)?,
            self.tokens as i32,
            n,
            k,
            alpha,
            beta0,
        )?;
        if self.profile == GrNativeProfile::HighAndLow {
            blas.gemm_bf16(
                self.handle(low)?,
                weight,
                self.handle(output)?,
                self.tokens as i32,
                n,
                k,
                alpha,
                beta1,
            )?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)] // One complete retained command/drain ownership set.
    fn finish(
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
    ) -> Result<super::gr_batch_read::GrMicroValues> {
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
        Ok(super::gr_batch_read::GrMicroValues { mixed, inject })
    }
    pub fn inject(
        &mut self,
        blocks: &[f32],
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Box<[f32]>> {
        if self.phase != 1 {
            return Err(Error::InvalidQwenShape);
        }
        workspace.validate_context(self.context)?;
        self.validate(&[])?;
        for (i, buffer) in self.buffers.iter().flatten().enumerate() {
            workspace.reject_alias(self.handle(i)?, buffer.bytes)?;
        }
        let blas = workspace.blas()?;
        if blocks.len() != self.tokens * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if blocks.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro block finite"));
        }
        self.buffers[13]
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from_owned(encode(blocks)?)?;
        let flags = self.handle(14)?;
        let mut args = vec![
            Self::args(vec![
                A::Address(self.handle(0)?),
                A::Address(self.handle(13)?),
                A::Address(self.handle(12)?),
                A::I64(4),
                A::I64(self.tokens as i64),
            ]),
            self.scan(0, 10240, 7)?,
        ];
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
            self.launch(blas, 3, self.tokens * 10240, &mut args[0])?;
            self.launch(blas, 4, self.tokens * 10240, &mut args[1])?;
            eligible[7] = true;
            Ok(())
        })();
        // Original writes the real R bank in place. Any attempted failure
        // retires this bank phase; no retry can add the same block twice.
        // Mere completed numerical refusal does not poison the Context.
        self.phase = 2;
        self.finish(blas, commands, eligible, zero, args, readback, guard)?;
        let values = decode(self.buffer(0)?)?;
        self.phase = 0;
        Ok(values)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        // Every returned operation drained this model's borrowed stream.
        // Unknown completion already poisoned Context and retains ALL operands.
        if let Some(module) = self.module.take() {
            let closed = if self.context.is_poisoned() {
                std::mem::forget(module);
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => combine(module.close(), guard.finish()),
                    Err(error) => {
                        std::mem::forget(module);
                        Err(error)
                    }
                }
            };
            if closed.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            result = combine(result, closed);
        }
        if let Some(scalars) = self.scalars.take() {
            if self.context.is_poisoned() {
                std::mem::forget(scalars);
            }
        }
        for slot in self.buffers.iter_mut().rev() {
            if let Some(buffer) = slot.take() {
                let closed = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    self.context.retain_driver();
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if closed.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                result = combine(result, closed);
            }
        }
        result
    }
}
impl Drop for GrNativeBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
