//! Teardown of the Original sampler: releases buffers, kernel module and mapped staging inside an entered context,
//! or retains them when the context is poisoned.

use super::{Context, DeviceBuffer, Error, KernelModule, OriginalSampler, Result, combine};

impl<'ctx> OriginalSampler<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.is_released() {
            return Ok(());
        }
        self.failed = true;
        self.next_draft = None;
        let mut result = Ok(());
        for buffer in self.retired.drain(..) {
            result = combine(result, release_buffer(self.context, buffer));
        }
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
                result = combine(result, release_buffer(self.context, buffer));
            }
        }
        self.close_module_and_mapped(result)
    }
    fn is_released(&self) -> bool {
        self.module.is_none()
            && self.mapped.is_none()
            && self.buffers.iter().all(Option::is_none)
            && self.retired.is_empty()
    }
    /// The kernel module and the mapped staging go back inside an entered context; on a poisoned one they are retained.
    fn close_module_and_mapped(&mut self, result: Result<()>) -> Result<()> {
        if self.context.is_poisoned() {
            self.retain_module_and_mapped();
            return combine(result, Err(Error::ContextPoisoned));
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.retain_module_and_mapped();
                return combine(result, Err(e));
            }
        };
        let module = self.module.take().map_or(Ok(()), KernelModule::close);
        let mapped = self.mapped.take().map_or(Ok(()), |mut m| m.close());
        let pop = guard.finish();
        if module.is_err() || mapped.is_err() || pop.is_err() {
            self.context.poisoned.set(true);
        }
        combine(combine(combine(result, module), mapped), pop)
    }
    fn retain_module_and_mapped(&mut self) {
        if let Some(module) = self.module.take() {
            std::mem::forget(module);
        }
        if let Some(mapped) = self.mapped.take() {
            std::mem::forget(mapped);
        }
    }
}

/// Releases one buffer, or retains it on a poisoned context; a failure poisons the context.
fn release_buffer(context: &Context<'_>, buffer: DeviceBuffer<'_>) -> Result<()> {
    let r = if context.is_poisoned() {
        std::mem::forget(buffer);
        Err(Error::ContextPoisoned)
    } else {
        buffer.release()
    };
    if r.is_err() {
        context.poisoned.set(true);
    }
    r
}
