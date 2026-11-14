//! Construction and plumbing of the native GR batch: sizing, admission, buffer and module setup, alias checks,
//! kernel argument helpers, and the Original GEMM over the high (and low) image.

use super::{
    A, BYTES, Blas, Context, DeviceBuffer, ENTRIES, Error, GrNativeBatch, GrNativeProfile, KernelArguments,
    KernelModule, PTX, RESERVE, Result, combine, encode, ffi,
};
use crate::ple_batch_ffi::{GemmDims, GemmOperands, GemmScalars, LinearLaunch};

/// The buffer slots, weight and `n` x `k` shape of one Original GEMM.
#[derive(Clone, Copy)]
pub(in super::super) struct GemmRoles {
    pub(in super::super) input: usize,
    pub(in super::super) low: usize,
    pub(in super::super) weight: ffi::BufferHandle,
    pub(in super::super) output: usize,
    pub(in super::super) n: i32,
    pub(in super::super) k: i32,
}

impl<'ctx> GrNativeBatch<'ctx> {
    pub fn prompt_device_bytes(tokens: usize) -> Result<usize> {
        if !(1..=8192).contains(&tokens) {
            return Err(Error::InvalidQwenShape);
        }
        BYTES.iter().try_fold(0usize, |sum, n| sum.checked_add(n * tokens).ok_or(Error::BudgetExceeded))
    }
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
    ) -> Result<Self> {
        Self::new_bounded(context, tokens, streams, profile, 64)
    }
    pub(in super::super) fn new_bounded(
        context: &'ctx Context<'ctx>,
        tokens: usize,
        streams: &[f32],
        profile: GrNativeProfile,
        limit: usize,
    ) -> Result<Self> {
        Self::check_new_inputs(context, tokens, streams, limit)?;
        Self::check_new_budget(context, tokens)?;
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
        if let Err(primary) = owner.init_resources(streams) {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    fn check_new_inputs(context: &Context<'ctx>, tokens: usize, streams: &[f32], limit: usize) -> Result<()> {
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
        Ok(())
    }
    fn check_new_budget(context: &Context<'ctx>, tokens: usize) -> Result<()> {
        let bank = BYTES.iter().try_fold(0usize, |n, x| n.checked_add(x * tokens).ok_or(Error::BudgetExceeded))?;
        let required = bank.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    fn init_resources(&mut self, streams: &[f32]) -> Result<()> {
        let context = self.context;
        self.allocate_buffers()?;
        self.load_module()?;
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        self.buffers[0].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_owned(encode(streams)?)?;
        Ok(())
    }
    fn allocate_buffers(&mut self) -> Result<()> {
        for (i, n) in BYTES.into_iter().enumerate() {
            self.buffers[i] = Some(self.context.allocate(n * self.tokens)?);
        }
        Ok(())
    }
    fn load_module(&mut self) -> Result<()> {
        let context = self.context;
        let guard = context.enter()?;
        let loaded = (|| {
            self.module = Some(KernelModule::load(PTX, ENTRIES)?);
            Ok(())
        })();
        let pop = guard.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        combine(loaded, pop)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub(in super::super) fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.buffers.get(i).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)
    }
    pub(in super::super) fn handle(&self, i: usize) -> Result<ffi::BufferHandle> {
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
    pub(in super::super) fn validate(&self, weights: &[&DeviceBuffer<'_>]) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        for (i, b) in self.buffers.iter().enumerate() {
            let b = b.as_ref().ok_or(Error::ContextPoisoned)?;
            let h = self.handle(i)?;
            self.check_aliases(i, b, h, weights)?;
        }
        Ok(())
    }
    /// Buffer `i` overlaps no earlier buffer and no weight, and every weight belongs to this context.
    fn check_aliases(
        &self,
        i: usize,
        b: &DeviceBuffer<'_>,
        h: ffi::BufferHandle,
        weights: &[&DeviceBuffer<'_>],
    ) -> Result<()> {
        for prior in self.buffers[..i].iter().flatten() {
            if h.overlaps(b.bytes, prior.handle.ok_or(Error::ContextPoisoned)?, prior.bytes) {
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
        Ok(())
    }
    pub(in super::super) fn low(&self, slot: usize) -> Result<A> {
        if self.profile == GrNativeProfile::HighOnly { Ok(A::NullAddress) } else { Ok(A::Address(self.handle(slot)?)) }
    }
    pub(in super::super) fn args(values: Vec<A>) -> KernelArguments {
        KernelArguments::new(values)
    }
    pub(in super::super) fn scan(&self, slot: usize, width: usize, stage: u32) -> Result<KernelArguments> {
        Ok(Self::args(vec![
            A::Address(self.handle(slot)?),
            A::Address(self.handle(14)?),
            A::I64(width as i64),
            A::I64(self.tokens as i64),
            A::U32(stage),
        ]))
    }
    pub(in super::super) fn launch(
        &self,
        blas: &Blas,
        index: usize,
        count: usize,
        args: &mut KernelArguments,
    ) -> Result<()> {
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let stream = blas.stream();
        module.launch(index, LinearLaunch::new(count.div_ceil(256) as u32, 256, stream), args)
    }
    /// The Original GEMM over the high image (and the low image for `HighAndLow`); `scalars` is the owned
    /// `[alpha, beta0, beta1]` ABI.
    pub(in super::super) fn gemm(&self, blas: &Blas, roles: GemmRoles, scalars: &[f32; 3]) -> Result<()> {
        let GemmRoles { input, low, weight, output, n, k } = roles;
        let (alpha, beta0, beta1) = (&scalars[0], &scalars[1], &scalars[2]);
        let dims = GemmDims { tokens: self.tokens as i32, outputs: n, depth: k };
        let first = GemmOperands { x: self.handle(input)?, w: weight, y: self.handle(output)? };
        blas.gemm_bf16(first, dims, GemmScalars { alpha, beta: beta0 })?;
        if self.profile == GrNativeProfile::HighAndLow {
            let second = GemmOperands { x: self.handle(low)?, w: weight, y: self.handle(output)? };
            blas.gemm_bf16(second, dims, GemmScalars { alpha, beta: beta1 })?;
        }
        Ok(())
    }
}
