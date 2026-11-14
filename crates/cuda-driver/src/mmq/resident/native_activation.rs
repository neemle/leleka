//! Explicit native-activation policy; original D4 producer remains unchanged.
use super::{Context, DeviceBuffer, Error, FixedOperation, Layout, QueuedCommand, Result, combine, ffi};
pub(super) const CHARGE: usize = 184320;
pub(crate) fn asset() -> Result<&'static [u8]> {
    let b = include_bytes!("../../mmq_native_resident_d4.ptx");
    if b.len() != 5200
        || b.last() != Some(&0)
        || !b[..b.len() - 1].is_ascii()
        || b[..b.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&b[..b.len() - 1]) != EXPECTED_RAW_SHA
    {
        return Err(Error::InvalidDriverValue("native resident D4 artifact"));
    }
    Ok(b)
}
const EXPECTED_RAW_SHA: [u8; 32] = [
    0xea, 0x33, 0xd3, 0xd1, 0xdb, 0xc3, 0xc6, 0x39, 0x81, 0x55, 0xef, 0xa1, 0x92, 0xb5, 0xbb, 0x4d, 0x5a, 0x25, 0xf7,
    0x3f, 0x6e, 0x8a, 0xf6, 0x5f, 0x2d, 0xdc, 0x1b, 0x91, 0x95, 0xbb, 0x3e, 0xeb,
];
pub(super) struct NativeActivation<'ctx> {
    context: &'ctx Context<'ctx>,
    buffer: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    function: Option<ffi::FunctionHandle>,
}
impl<'ctx> NativeActivation<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(CHARGE).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, buffer: None, module: None, function: None };
        let result = (|| {
            owner.buffer = Some(context.allocate(CHARGE)?);
            let guard = context.enter()?;
            let load = (|| {
                let m = context.driver.api.load_native_resident_d4()?;
                owner.module = Some(m);
                owner.function = Some(context.driver.api.native_resident_d4_function(m)?);
                Ok(())
            })();
            combine(load, guard.finish())
        })();
        if let Err(e) = result {
            return combine(Err(e), owner.close());
        }
        Ok(owner)
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.context.is_poisoned()
            || self.context.handle.is_none()
            || self.module.is_none()
            || self.function.is_none()
        {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, b.context) || b.bytes != CHARGE {
            return Err(Error::ContextMismatch);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(CHARGE, 4)
    }
    pub(super) fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        self.check()?;
        self.buffer.as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn append(
        &self,
        commands: &mut Vec<QueuedCommand>,
        [input, packed, status]: [ffi::BufferHandle; 3],
        l: Layout,
    ) -> Result<()> {
        self.check()?;
        let native = self.admit_native(input, packed, status, &l)?;
        let guard = self.context.enter()?;
        let k = combine(self.context.fixed_kernel(FixedOperation::CommonQuantize), guard.finish())?;
        commands.push(QueuedCommand::NativeQuantize(
            k.function,
            (l.columns * l.tokens).div_ceil(256),
            ffi::Q8QuantizeArguments::new(input, native, status, l.columns * l.tokens),
        ));
        commands.push(QueuedCommand::Helper(
            self.function.ok_or(Error::ContextPoisoned)?,
            (l.packed / 4) as u32,
            ffi::MmqResidentArguments::native_resident_d4(native, packed, status, l.columns, l.tokens),
        ));
        Ok(())
    }
    /// The native scratch handle, after the layout is proven and no operand overlaps the scratch.
    fn admit_native(
        &self,
        input: ffi::BufferHandle,
        packed: ffi::BufferHandle,
        status: ffi::BufferHandle,
        l: &Layout,
    ) -> Result<ffi::BufferHandle> {
        if !matches!(l.columns, 640 | 2560) || !(1..=64).contains(&l.tokens) {
            return Err(Error::InvalidProjectionShape);
        }
        let native = self.buffer()?.handle.ok_or(Error::ContextPoisoned)?;
        let n = l.columns as usize / 32 * l.tokens as usize * 36;
        native.validate_projection_extent(n, 4)?;
        if input.overlaps(l.input, native, CHARGE)
            || packed.overlaps(l.packed, native, CHARGE)
            || status.overlaps(4, native, CHARGE)
        {
            return Err(Error::OutputAliasesInput);
        }
        Ok(native)
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.function = None;
        let a = self.buffer.take().map_or(Ok(()), |b| {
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
impl Drop for NativeActivation<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
