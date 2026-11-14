//! Teardown of the MoE prompt device: closes kernel modules and releases buffers under the context guard, or leaks
//! them when the context is poisoned so a failed close never frees GPU memory a stuck stream may still touch.

use super::{Error, OriginalMoePromptDevice, Result, combine};

impl<'ctx> OriginalMoePromptDevice<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.is_released() {
            return Ok(());
        }
        if self.context.is_poisoned() {
            self.retain_poisoned();
            return Err(Error::ContextPoisoned);
        }
        let guard = self.context.enter()?;
        let mut result = Ok(());
        for module in [&mut self.moe, &mut self.dequant] {
            if let Some(module) = module.take() {
                result = combine(result, module.close());
            }
        }
        result = combine(result, guard.finish());
        for buffer in [&mut self.status, &mut self.scratch] {
            if let Some(buffer) = buffer.take() {
                result = combine(result, buffer.release());
            }
        }
        self.failed = true;
        result
    }
    fn is_released(&self) -> bool {
        self.status.is_none() && self.scratch.is_none() && self.moe.is_none() && self.dequant.is_none()
    }
    fn retain_poisoned(&mut self) {
        if let Some(v) = self.status.take() {
            std::mem::forget(v);
        }
        if let Some(v) = self.scratch.take() {
            std::mem::forget(v);
        }
        if let Some(v) = self.moe.take() {
            std::mem::forget(v);
        }
        if let Some(v) = self.dequant.take() {
            std::mem::forget(v);
        }
        self.context.retain_driver();
    }
}
