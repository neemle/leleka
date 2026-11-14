//! Teardown and plumbing of the GDN row queue: closing it releases the status buffer and helper module (poisoning the
//! context on failure), Drop closes it, plus host staging allocation and the launch of one queued command.

use super::{Command, Context, DeviceBuffer, Error, GdnRowQueue, Result, combine, ffi};

impl GdnRowQueue<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernels = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            result = combine(result, self.release_status(buffer));
        }
        if let Some(module) = self.module.take() {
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
impl Drop for GdnRowQueue<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
impl Command {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Guard(f, words, a) => api.launch_mmq_resident(*f, *words, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}
