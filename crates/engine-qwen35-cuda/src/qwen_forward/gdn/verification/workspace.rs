//! Methods of `Workspace`: `bind_native_fused`.
//! Split out of `verification` to keep its files under the line limit.

use super::{ActiveLease, Error, Rc, RefCell, Result, Workspace, driver_error};

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl<'ctx> Workspace<'ctx> {
    pub(in super::super) fn bind_native_fused(
        &mut self,
        lease: &Rc<ActiveLease>,
        program: Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>,
    ) -> Result<()> {
        self.check(lease)?;
        program
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?
            .validate_context(self.context)
            .map_err(driver_error)?;
        if let Some((generation, current)) = &self.native_fused {
            if *generation != lease.generation || !Rc::ptr_eq(current, &program) {
                return Err(Error::IdentityMismatch);
            }
        } else {
            self.native_fused = Some((lease.generation, program));
        }
        Ok(())
    }
}
