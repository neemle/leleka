//! `MtpInputWorkspace` teardown and use: `close_inner`, retiring its buffers and module, `Drop`, the staging buffer and
//! the `Command` launch.
//! Apart from `mtp_input_workspace.rs`, which holds the types and fields.

use super::{Command, Context, DeviceBuffer, Error, MtpInputWorkspace, Result, combine, ffi};

impl MtpInputWorkspace<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernels = None;
        let mut result = Ok(());
        for buffer in &mut self.buffers {
            if let Some(buffer) = buffer.take() {
                result = combine(result, retire_buffer(self.context, buffer));
            }
        }
        if let Some(module) = self.module.take() {
            result = combine(result, retire_module(self.context, module));
        }
        result
    }
}
fn retire_buffer(context: &Context<'_>, buffer: DeviceBuffer<'_>) -> Result<()> {
    let release = if context.is_poisoned() {
        std::mem::forget(buffer);
        Err(Error::ContextPoisoned)
    } else {
        buffer.release()
    };
    if release.is_err() {
        context.poisoned.set(true);
    }
    release
}
fn retire_module(context: &Context<'_>, module: ffi::ModuleHandle) -> Result<()> {
    let release = if context.is_poisoned() {
        context.retain_driver();
        Err(Error::ContextPoisoned)
    } else {
        match context.enter() {
            Ok(guard) => {
                let unload = context.driver.api.unload(module);
                let pop = guard.finish();
                combine(unload, pop)
            }
            Err(error) => Err(error),
        }
    };
    if release.is_err() {
        context.poisoned.set(true);
        context.retain_driver();
    }
    release
}
impl Drop for MtpInputWorkspace<'_> {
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
            Self::Guard(f, grid, a) => api.launch_mmq_resident(*f, *grid, a),
            Self::Quant(f, grid, a) => api.launch_q8_quantize(*f, *grid, a),
            Self::Common(f, grid, a) => api.launch_projection(*f, *grid, a),
            Self::Qwen(f, operation, a) => api.launch_qwen(*f, *operation, a),
        }
    }
}
