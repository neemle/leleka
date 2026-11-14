//! Pre-allocated device buffers of the fixed-ABI draft MoE workspace (`FixedBuffers`) and its public owner
//! `MtpExpertWorkspace`. Buffers are taken for an invocation and put back after it; a failed context or a missing
//! buffer is refused, and every buffer is released on close or drop.

use super::{
    ALLOCATED_BYTES, BindingIdentity, CHARGES, Cell, Context, DEVICE_PEAK, DeviceBuffer, Error, ExpertInputs,
    FixedBuffers, FrameAnchor, MtpExpertWorkspace, Rc, Result, Slot, WorkspaceClaim, compose, moe_driver_error,
    preflight,
};

impl<'ctx> FixedBuffers<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        preflight(context, ALLOCATED_BYTES.checked_add(DEVICE_PEAK).ok_or(Error::Overflow)?)?;
        let mut storage = Self { context, buffers: std::array::from_fn(|_| None), failed: false };
        for (index, charge) in CHARGES.into_iter().enumerate() {
            match context.allocate(charge).map_err(moe_driver_error) {
                Ok(buffer) => storage.buffers[index] = Some(buffer),
                Err(primary) => {
                    let _ = storage.close_inner();
                    return Err(primary);
                }
            }
        }
        Ok(storage)
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        for (buffer, charge) in self.buffers.iter().zip(CHARGES) {
            if buffer.as_ref().is_none_or(|b| b.len() != charge) {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(super) fn take(&mut self, slot: Slot) -> Result<DeviceBuffer<'ctx>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        self.buffers[slot as usize].take().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn put(&mut self, slot: Slot, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if buffer.len() != slot.bytes() || self.buffers[slot as usize].is_some() {
            self.failed = true;
            let _ = buffer.release();
            return Err(Error::IdentityMismatch);
        }
        self.buffers[slot as usize] = Some(buffer);
        Ok(())
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        let mut first = (self.failed || self.context.is_poisoned()).then_some(Error::CudaExecution);
        self.failed = true;
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take()
                && let Err(error) = buffer.release().map_err(moe_driver_error)
            {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}
impl Drop for FixedBuffers<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> MtpExpertWorkspace<'ctx> {
    pub(in crate::qwen_forward) fn new(
        binding: BindingIdentity,
        owner: Rc<()>,
        context: &'ctx Context<'ctx>,
    ) -> Result<Self> {
        Ok(Self { binding, owner, storage: FixedBuffers::new(context)? })
    }
    pub(in crate::qwen_forward) fn compose(
        &mut self,
        anchor: FrameAnchor<'_, '_>,
        claim: WorkspaceClaim<'_, '_>,
        inputs: ExpertInputs<'_, '_, '_>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Box<[f32]>> {
        let FrameAnchor { binding, frame, session } = anchor;
        let WorkspaceClaim { owner, context } = claim;
        frame.validate(binding, session)?;
        if !self.binding.matches(&binding.identity())
            || !Rc::ptr_eq(&self.owner, owner)
            || !std::ptr::eq(self.storage.context, context)
            || !std::ptr::eq(context, session.mtp_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        self.storage.check()?;
        let result = compose(&mut self.storage, inputs, failed);
        result.and_then(|values| frame.validate(binding, session).map(|()| values))
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.storage.close_inner()
    }
}
