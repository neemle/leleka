//! One current-source slot; no recurrent or cross-token cache identity.
use super::{
    BindingIdentity, Context, DeviceBuffer, Error, QsaMatrixRole, Result, admit_budget,
    driver_error, validate_values,
};
use std::{
    cell::{Cell, RefMut},
    rc::Rc,
};

pub(in crate::qwen_forward) const INPUT_BYTES: usize = 2560 * 4;
pub(in crate::qwen_forward) struct QsaInputScratch<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    buffer: DeviceBuffer<'ctx>,
    failed: Rc<Cell<bool>>,
    #[cfg(test)]
    pub(super) uploads: usize,
}
pub(in crate::qwen_forward) struct QsaInputLease<'slot, 'source, 'ctx> {
    slot: RefMut<'slot, QsaInputScratch<'ctx>>,
    source: &'source [f32],
    layer: u32,
}
impl<'ctx> QsaInputScratch<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        let charged = context
            .allocated_bytes()
            .checked_add(INPUT_BYTES)
            .ok_or(Error::Overflow)?;
        if charged
            .checked_add(128 * 1024 * 1024)
            .is_none_or(|peak| peak > context.budget_bytes())
        {
            return Err(Error::InputAllocation);
        }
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
    ) -> Result<QsaInputLease<'slot, 'source, 'ctx>> {
        if slot.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !slot.binding.matches(binding) || !std::ptr::eq(slot.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if layer >= 48 || layer % 4 != 3 {
            return Err(Error::InvalidLayer);
        }
        validate_values(source, 2560)?;
        admit_budget(context)?;
        if slot.buffer.len() != INPUT_BYTES {
            return Err(Error::InvalidDimension);
        }
        let mut bytes = [0u8; INPUT_BYTES];
        for (value, word) in source.iter().zip(bytes.as_chunks_mut::<4>().0) {
            *word = value.to_le_bytes();
        }
        if let Err(error) = slot.buffer.copy_from(&bytes) {
            slot.failed.set(true);
            return Err(driver_error(error));
        }
        #[cfg(test)]
        {
            slot.uploads += 1;
        }
        Ok(QsaInputLease {
            slot,
            source,
            layer,
        })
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
impl<'ctx> QsaInputLease<'_, '_, 'ctx> {
    pub(super) fn buffer(
        &self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        layer: u32,
        role: QsaMatrixRole,
        source: &[f32],
    ) -> Result<&DeviceBuffer<'ctx>> {
        if !self.slot.binding.matches(binding)
            || !std::ptr::eq(self.slot.context, context)
            || self.layer != layer
            || !std::ptr::eq(self.source, source)
        {
            return Err(Error::IdentityMismatch);
        }
        if !matches!(
            role,
            QsaMatrixRole::Q
                | QsaMatrixRole::K
                | QsaMatrixRole::V
                | QsaMatrixRole::IndexQ
                | QsaMatrixRole::IndexK
        ) {
            return Err(Error::InvalidDimension);
        }
        self.activation(context, 2560)
    }
    pub(super) fn activation(
        &self,
        context: &Context<'_>,
        columns: usize,
    ) -> Result<&DeviceBuffer<'ctx>> {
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
    pub(super) fn failure_flag(&self) -> &Cell<bool> {
        &self.slot.failed
    }
}
