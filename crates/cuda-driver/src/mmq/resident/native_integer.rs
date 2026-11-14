//! Unadmitted native IQ3 integer dots + original warp reducer; explicit policy only.
use super::{Context, DeviceBuffer, Error, Layout, QueuedCommand, Result, combine, ffi};
/// 640 rows * 80 actual Q8 groups * 64 tokens * sizeof(i32).
pub(super) const CHARGE: usize = 13_107_200;
/// Actual root GPU-hidden NVCC 12.8.93 sm_120 asset; explicit experimental policy.
pub(crate) fn asset() -> Result<&'static [u8]> {
    let b = include_bytes!("../../iq3_native_integer_mma.ptx");
    if b.len() != 17928 || b.last() != Some(&0) || !b[..b.len() - 1].is_ascii() || b[..b.len() - 1].contains(&0) {
        return Err(Error::InvalidDriverValue("IQ3 native integer MMA PTX encoding"));
    }
    if crate::qwen_ffi::sha256(&b[..b.len() - 1])
        != [
            59, 251, 32, 197, 49, 208, 213, 116, 205, 208, 18, 218, 159, 208, 202, 224, 99, 246, 22, 209, 160, 112,
            224, 32, 23, 153, 171, 17, 215, 54, 142, 99,
        ]
    {
        return Err(Error::InvalidDriverValue("IQ3 native integer MMA PTX digest"));
    }
    Ok(b)
}
pub(super) struct NativeInteger<'ctx> {
    context: &'ctx Context<'ctx>,
    dots: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; 2]>,
}
impl<'ctx> NativeInteger<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        asset()?;
        if context.allocated_bytes().checked_add(CHARGE).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, dots: None, module: None, functions: None };
        let result = owner.initialize();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    fn initialize(&mut self) -> Result<()> {
        let context = self.context;
        self.dots = Some(context.allocate(CHARGE)?);
        let guard = context.enter()?;
        let load = self.load_functions();
        combine(load, guard.finish())
    }
    fn load_functions(&mut self) -> Result<()> {
        let api = &self.context.driver.api;
        let m = api.load_iq3_native_integer()?;
        self.module = Some(m);
        self.functions = Some([api.iq3_native_integer_function(m, false)?, api.iq3_native_integer_function(m, true)?]);
        Ok(())
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.context.is_poisoned()
            || self.context.handle.is_none()
            || self.module.is_none()
            || self.functions.is_none()
        {
            return Err(Error::ContextPoisoned);
        }
        let b = self.dots.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, b.context) || b.bytes != CHARGE {
            return Err(Error::ContextMismatch);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(CHARGE, 4)
    }
    pub(super) fn overlaps(&self, h: ffi::BufferHandle, bytes: usize) -> Result<bool> {
        self.check()?;
        let d = self.dots.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok(d.handle.ok_or(Error::ContextPoisoned)?.overlaps(CHARGE, h, bytes))
    }
    pub(super) fn append(
        &self,
        commands: &mut Vec<QueuedCommand>,
        [weights, packed, output]: [ffi::BufferHandle; 3],
        l: Layout,
    ) -> Result<()> {
        self.check()?;
        Self::check_layout(&l)?;
        let dh = self.admit_handles(weights, packed, output, &l)?;
        let fs = self.functions.ok_or(Error::ContextPoisoned)?;
        commands.push(QueuedCommand::NativeIntegerDot(
            fs[0],
            l.tokens,
            ffi::Iq3NativeIntegerArguments::dot(weights, packed, dh, l.tokens),
        ));
        commands.push(QueuedCommand::NativeIntegerReduce(
            fs[1],
            l.tokens,
            ffi::Iq3NativeIntegerArguments::reduce(weights, packed, dh, output, l.tokens),
        ));
        Ok(())
    }
    /// GU18's exact shape/layout; this method is private to native-policy workspace.
    fn check_layout(l: &Layout) -> Result<()> {
        if l.rows != 640
            || l.columns != 2560
            || l.qk != 256
            || l.block_bytes != 98
            || l.raw_weight != 627200
            || l.payload != 2880 * l.tokens as usize
            || l.packed != l.payload + 9216
            || l.output != 2560 * l.tokens as usize
            || !(1..=64).contains(&l.tokens)
        {
            return Err(Error::UnsupportedProjection);
        }
        Ok(())
    }
    /// The dots handle, after the operand extents and their non-overlap with the dots buffer are proven.
    fn admit_handles(
        &self,
        weights: ffi::BufferHandle,
        packed: ffi::BufferHandle,
        output: ffi::BufferHandle,
        l: &Layout,
    ) -> Result<ffi::BufferHandle> {
        weights.validate_projection_extent(l.weight, 2)?;
        packed.validate_projection_extent(l.packed, 16)?;
        output.validate_projection_extent(l.output, 4)?;
        let dh = self.dots.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        dh.validate_projection_extent(CHARGE, 4)?;
        for (h, n) in [(weights, l.weight), (packed, l.packed), (output, l.output)] {
            if dh.overlaps(CHARGE, h, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(dh)
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.functions = None;
        let a = self.dots.take().map_or(Ok(()), |b| {
            if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            }
        });
        let b = self.module.take().map_or(Ok(()), |m| match self.context.enter() {
            Ok(g) => combine(self.context.driver.api.unload(m), g.finish()),
            Err(e) => Err(e),
        });
        if a.is_err() || b.is_err() {
            self.context.poisoned.set(true);
        }
        combine(a, b)
    }
}
impl Drop for NativeInteger<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
