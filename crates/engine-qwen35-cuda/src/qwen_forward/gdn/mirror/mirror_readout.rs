//! The readout of one mirror step: the device buffer and the finite host values read back from it.
//! Only the recurrence producer can pair the buffer with its readback; dropping it frees the device buffer.
use crate::qwen_forward::gdn::shape_of;

use super::{DeviceBuffer, Error, MirrorReadout, Rc, ReadoutClaim, Result, driver_error, validate_values, GdnShape};

impl<'ctx> MirrorReadout<'ctx> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn test_values(&self) -> Result<&[f32]> {
        self.values.as_deref().ok_or(Error::IdentityMismatch)
    }

    pub(in super::super) fn into_parts(
        mut self,
        claim: ReadoutClaim<'_, '_>,
    ) -> Result<(DeviceBuffer<'ctx>, Box<[f32]>)> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        if !self.same_owner(claim) {
            return Err(Error::IdentityMismatch);
        }
        if self.buffer.as_ref().is_none_or(|b| b.len() != shape_of(self.context).values * 4) {
            return Err(Error::InvalidDimension);
        }
        validate_values(self.values.as_deref().ok_or(Error::IdentityMismatch)?, shape_of(self.context).values)?;
        Ok((self.buffer.take().ok_or(Error::IdentityMismatch)?, self.values.take().ok_or(Error::IdentityMismatch)?))
    }
    fn same_owner(&self, claim: ReadoutClaim<'_, '_>) -> bool {
        let ReadoutClaim { context, failed, prior, identity, scope } = claim;
        std::ptr::eq(self.context, context)
            && Rc::ptr_eq(&self.failed, failed)
            && self.source.same_state(prior)
            && self.identity == Some(identity)
            && self.scope.as_ref().is_some_and(|key| Rc::ptr_eq(key, scope))
    }
    pub(super) fn into_host(mut self) -> Result<Box<[f32]>> {
        if let Some(buffer) = self.buffer.take() {
            buffer.release().map_err(|error| {
                self.failed.set(true);
                driver_error(error)
            })?;
        }
        self.values.take().ok_or(Error::IdentityMismatch)
    }
}
impl Drop for MirrorReadout<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take()
            && buffer.release().is_err()
        {
            self.failed.set(true);
        }
    }
}
