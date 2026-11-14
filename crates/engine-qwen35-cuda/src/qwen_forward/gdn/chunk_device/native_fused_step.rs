//! The in-place fused T1 recurrence of a verification `GdnChunkDevice`: bind the closed fused program to its
//! workspace, hand out the step operands, complete the step. Also the Drop that cleans up the chunk's device owners.

use super::{DeviceBuffer, Error, GdnChunkDevice, GdnChunkRow, Rc, Result};

impl Drop for GdnChunkDevice<'_> {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> GdnChunkDevice<'ctx> {
    pub(in super::super) fn bind_native_fused(
        &self,
        row: &GdnChunkRow,
        program: Rc<std::cell::RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>,
    ) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        let (workspace, lease) = self.verification.as_ref().ok_or(Error::IdentityMismatch)?;
        workspace.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.bind_native_fused(lease, program)
    }
    pub(in super::super) fn native_fused_operands(
        &self,
        row: &GdnChunkRow,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        Ok((
            self.initial
                .as_ref()
                .filter(|_| self.cursor == 0)
                .or(self.state.as_ref())
                .ok_or(Error::IdentityMismatch)?,
            self.next.as_ref().ok_or(Error::IdentityMismatch)?,
        ))
    }
    pub(in super::super) fn complete_native_fused_step(&mut self, row: &GdnChunkRow) -> Result<()> {
        self.validate_row(row, &self.start.binding(), self.context)?;
        self.inflight = true;
        Ok(())
    }
}
