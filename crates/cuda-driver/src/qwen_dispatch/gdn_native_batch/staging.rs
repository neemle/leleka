//! Teardown of the batched GDN prefill owner: releasing the status buffer and kernel modules (poisoning the context
//! on failure), Drop, and the host staging buffer allocation.

use super::{DeviceBuffer, Error, GdnPrefillBatch, Result, combine, ffi};

pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl GdnPrefillBatch<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            result = combine(result, self.release_status(buffer));
        }
        let modules = std::mem::take(&mut self.modules);
        for module in modules.into_iter().flatten() {
            result = combine(result, self.release_module(module));
        }
        result
    }
    fn release_status(&self, buffer: DeviceBuffer<'_>) -> Result<()> {
        let release = if self.context.is_poisoned() {
            std::mem::forget(buffer);
            Err(Error::ContextPoisoned)
        } else {
            buffer.release()
        };
        if release.is_err() {
            self.context.poisoned.set(true);
        }
        release
    }
    fn release_module(&self, module: ffi::ModuleHandle) -> Result<()> {
        let release = if self.context.is_poisoned() {
            self.context.retain_driver();
            Err(Error::ContextPoisoned)
        } else {
            match self.context.enter() {
                Ok(guard) => {
                    let unload = self.context.driver.api.unload(module);
                    let pop = guard.finish();
                    combine(unload, pop)
                }
                Err(error) => Err(error),
            }
        };
        if release.is_err() {
            self.context.poisoned.set(true);
            self.context.retain_driver();
        }
        release
    }
}
impl Drop for GdnPrefillBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
