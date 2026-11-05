//! Moved out of the parent module by STRA-338: impl MtpInputWorkspace, impl Drop_for_MtpInputWorkspace, fn staging, impl Command.

#[allow(unused_imports)]
use super::*;


impl MtpInputWorkspace<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernels = None;
        let mut result = Ok(());
        for buffer in &mut self.buffers {
            if let Some(buffer) = buffer.take() {
                let release = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if release.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, release);
            }
        }
        if let Some(module) = self.module.take() {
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
            result = combine(result, release);
        }
        result
    }
}
impl Drop for MtpInputWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
impl Command {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        let api = &context.driver.api;
        match self {
            Self::Guard(f, grid, a) => api.launch_mmq_resident(*f, *grid, a),
            Self::Quant(f, grid, a) => api.launch_q8_quantize(*f, *grid, a),
            Self::Common(f, grid, a) => api.launch_projection(*f, *grid, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}
