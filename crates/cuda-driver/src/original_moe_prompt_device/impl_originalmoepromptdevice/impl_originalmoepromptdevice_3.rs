//! Moved out of the parent module by STRA-338: impl OriginalMoePromptDevice (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMoePromptDevice<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.status.is_none()
            && self.scratch.is_none()
            && self.moe.is_none()
            && self.dequant.is_none()
        {
            return Ok(());
        }
        if self.context.is_poisoned() {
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
}
