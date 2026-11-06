//! One actor-owned activation slot; every layer lease copies its immutable source.
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, GdnMatrixRole, Result, driver_error, preflight_budget,
    validate_values,
};
use std::{
    cell::{Cell, RefMut},
    rc::Rc,
};

pub(in crate::qwen_forward) const INPUT_BYTES: usize = 2560 * 4;

pub(in crate::qwen_forward) struct GdnInputScratch<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    buffer: DeviceBuffer<'ctx>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    pub(super) uploads: usize,
}
pub(in crate::qwen_forward) struct GdnInputLease<'slot, 'source, 'ctx> {
    slot: RefMut<'slot, GdnInputScratch<'ctx>>,
    source: &'source [f32],
    layer: u32,
}
impl<'ctx> GdnInputScratch<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        let peak = context.allocated_bytes().checked_add(INPUT_BYTES).ok_or(Error::Overflow)?;
        preflight_budget(context.budget_bytes(), peak)?;
        let buffer = context.allocate(INPUT_BYTES).map_err(driver_error)?;
        Ok(Self {
            context,
            binding,
            buffer,
            failed,
            #[cfg(test)]
            uploads: 0,
        })
    }
    pub(in crate::qwen_forward) fn lease<'slot, 'source>(
        mut slot: RefMut<'slot, Self>,
        binding: &BindingIdentity,
        context: &Context<'_>,
        layer: u32,
        source: &'source [f32],
    ) -> Result<GdnInputLease<'slot, 'source, 'ctx>> {
        slot.admit_source(binding, context, layer, source)?;
        slot.write_source(source)?;
        Ok(GdnInputLease { slot, source, layer })
    }
    fn admit_source(&self, binding: &BindingIdentity, context: &Context<'_>, layer: u32, source: &[f32]) -> Result<()> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(binding) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if layer >= 48 {
            return Err(Error::InvalidLayer);
        }
        validate_values(source, 2560)?;
        if self.buffer.len() != INPUT_BYTES {
            return Err(Error::InvalidDimension);
        }
        Ok(())
    }
    fn write_source(&mut self, source: &[f32]) -> Result<()> {
        let mut bytes = [0u8; INPUT_BYTES];
        for (value, word) in source.iter().zip(bytes.as_chunks_mut::<4>().0) {
            *word = value.to_le_bytes();
        }
        // No old-source key exists. A failed overwrite makes this entire actor cache sticky.
        if let Err(error) = self.buffer.copy_from(&bytes) {
            self.failed.set(true);
            return Err(driver_error(error));
        }
        #[cfg(test)]
        {
            self.uploads += 1;
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(self) -> Result<()> {
        let primary = self.failed.get().then_some(Error::CudaExecution);
        let cleanup = self.buffer.release().map_err(driver_error);
        if cleanup.is_err() {
            self.failed.set(true);
        }
        primary.map_or(cleanup, Err)
    }
}
impl<'ctx> GdnInputLease<'_, '_, 'ctx> {
    pub(super) fn activation(&self, context: &Context<'_>, columns: usize) -> Result<&DeviceBuffer<'ctx>> {
        if self.slot.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !std::ptr::eq(self.slot.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if columns != 2560 || self.slot.buffer.len() != INPUT_BYTES {
            return Err(Error::InvalidDimension);
        }
        Ok(&self.slot.buffer)
    }
    pub(super) fn buffer(
        &self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        layer: u32,
        role: GdnMatrixRole,
        source: &[f32],
    ) -> Result<&DeviceBuffer<'ctx>> {
        if self.slot.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.slot.binding.matches(binding)
            || !std::ptr::eq(self.slot.context, context)
            || self.layer != layer
            || !std::ptr::eq(self.source, source)
        {
            return Err(Error::IdentityMismatch);
        }
        if !matches!(role, GdnMatrixRole::Qkv | GdnMatrixRole::Alpha | GdnMatrixRole::Beta | GdnMatrixRole::Z)
            || self.slot.buffer.len() != INPUT_BYTES
        {
            return Err(Error::InvalidDimension);
        }
        Ok(&self.slot.buffer)
    }
    pub(super) fn poison(&self) {
        self.slot.failed.set(true);
    }
}
