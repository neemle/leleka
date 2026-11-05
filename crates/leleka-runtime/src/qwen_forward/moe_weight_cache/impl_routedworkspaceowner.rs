//! Moved out of the parent module by STRA-338: impl RoutedWorkspaceOwner, impl Drop_for_RoutedWorkspaceOwner, impl RoutedResidentOwner, impl Drop_for_RoutedResidentOwner, impl MtpInputWorkspaceOwner, impl Drop_for_MtpInputWorkspaceOwner.

#[allow(unused_imports)]
use super::*;

impl<'ctx> RoutedWorkspaceOwner<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.routed_group_workspace().map_err(driver_error)?;
        if workspace.allocated_bytes() != 46_596 {
            let _ = workspace.close();
            return Err(Error::IdentityMismatch);
        }
        Ok(Self {
            context,
            workspace: RefCell::new(Some(workspace)),
            failed: Cell::new(false),
        })
    }
    pub(in crate::qwen_forward) fn matches_context(&self, context: &Context<'_>) -> bool {
        std::ptr::eq(self.context, context)
    }
    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed.get() || self.context.is_poisoned()
    }
    pub(in crate::qwen_forward) fn with_workspace<T>(
        &self,
        execute: impl FnOnce(&mut RoutedGroupWorkspace<'ctx>) -> Result<T>,
    ) -> Result<T> {
        if self.is_failed() {
            return Err(Error::CudaExecution);
        }
        let mut loan = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let workspace = loan.as_mut().ok_or(Error::IdentityMismatch)?;
        if workspace.is_failed() {
            self.failed.set(true);
            return Err(Error::CudaExecution);
        }
        let result = execute(workspace);
        if workspace.is_failed()
            || self.context.is_poisoned()
            || matches!(result, Err(Error::CudaExecution))
        {
            self.failed.set(true);
        }
        result
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        let release = self
            .workspace
            .get_mut()
            .take()
            .map_or(Ok(()), |workspace| workspace.close().map_err(driver_error));
        if release.is_err() {
            self.failed.set(true);
        }
        if self.is_failed() {
            Err(Error::CudaExecution)
        } else {
            release
        }
    }
}
impl Drop for RoutedWorkspaceOwner<'_> {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.get_mut().take()
            && workspace.close().is_err()
        {
            self.failed.set(true);
        }
    }
}
impl<'ctx> RoutedResidentOwner<'ctx> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.routed_resident_queue().map_err(driver_error)?;
        if workspace.allocated_bytes() != 46_612 {
            let _ = workspace.close();
            return Err(Error::IdentityMismatch);
        }
        Ok(Self {
            context,
            workspace: RefCell::new(Some(workspace)),
            failed: Cell::new(false),
            #[cfg(test)]
            completions: Cell::new(0),
        })
    }
    pub(in crate::qwen_forward) fn matches_context(&self, context: &Context<'_>) -> bool {
        std::ptr::eq(self.context, context)
    }
    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed.get() || self.context.is_poisoned()
    }
    pub(in crate::qwen_forward) fn with_queue<T>(
        &self,
        execute: impl FnOnce(&mut leleka_cuda_driver::RoutedResidentQueue<'ctx>) -> Result<T>,
    ) -> Result<T> {
        if self.is_failed() {
            return Err(Error::CudaExecution);
        }
        let mut loan = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let workspace = loan.as_mut().ok_or(Error::IdentityMismatch)?;
        if workspace.is_failed() {
            self.failed.set(true);
            return Err(Error::CudaExecution);
        }
        let result = execute(workspace);
        if workspace.is_failed()
            || self.context.is_poisoned()
            || matches!(result, Err(Error::CudaExecution))
        {
            self.failed.set(true);
        }
        #[cfg(test)]
        if result.is_ok() {
            self.completions
                .set(self.completions.get().saturating_add(1));
        }
        result
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        let release = self
            .workspace
            .get_mut()
            .take()
            .map_or(Ok(()), |workspace| workspace.close().map_err(driver_error));
        if release.is_err() {
            self.failed.set(true);
        }
        if self.is_failed() {
            Err(Error::CudaExecution)
        } else {
            release
        }
    }
}
impl Drop for RoutedResidentOwner<'_> {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.get_mut().take()
            && workspace.close().is_err()
        {
            self.failed.set(true);
        }
    }
}
impl<'ctx> MtpInputWorkspaceOwner<'ctx> {
    pub(super) fn new(binding: BindingIdentity, context: &'ctx Context<'ctx>) -> Result<Self> {
        let workspace = context.mtp_input_workspace().map_err(driver_error)?;
        if workspace.allocated_bytes() != MTP_INPUT_WORKSPACE_BYTES {
            let _ = workspace.close();
            return Err(Error::IdentityMismatch);
        }
        Ok(Self {
            binding,
            context,
            workspace: RefCell::new(Some(workspace)),
            failed: Cell::new(false),
        })
    }
    pub(super) fn is_failed(&self) -> bool {
        self.failed.get() || self.context.is_poisoned()
    }
    pub(in crate::qwen_forward) fn with_workspace<T>(
        &self,
        execute: impl FnOnce(&mut MtpInputWorkspace<'ctx>) -> Result<T>,
    ) -> Result<T> {
        if self.is_failed() {
            return Err(Error::CudaExecution);
        }
        let mut loan = self
            .workspace
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let workspace = loan.as_mut().ok_or(Error::IdentityMismatch)?;
        if workspace.is_failed() {
            self.failed.set(true);
            return Err(Error::CudaExecution);
        }
        let result = execute(workspace);
        if workspace.is_failed()
            || self.context.is_poisoned()
            || matches!(result, Err(Error::CudaExecution))
        {
            self.failed.set(true);
        }
        result
    }
    pub(super) fn close(mut self) -> Result<()> {
        let release = self
            .workspace
            .get_mut()
            .take()
            .map_or(Ok(()), |workspace| workspace.close().map_err(driver_error));
        if release.is_err() {
            self.failed.set(true);
        }
        if self.is_failed() {
            Err(Error::CudaExecution)
        } else {
            release
        }
    }
}
impl Drop for MtpInputWorkspaceOwner<'_> {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.get_mut().take()
            && workspace.close().is_err()
        {
            self.failed.set(true);
        }
    }
}
