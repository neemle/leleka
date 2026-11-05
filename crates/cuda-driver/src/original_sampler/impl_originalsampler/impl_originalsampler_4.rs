//! Moved out of the parent module by STRA-338: impl OriginalSampler (4).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalSampler<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.module.is_none()
            && self.mapped.is_none()
            && self.buffers.iter().all(Option::is_none)
            && self.retired.is_empty()
        {
            return Ok(());
        }
        self.failed = true;
        self.next_draft = None;
        let mut result = Ok(());
        for buffer in self.retired.drain(..) {
            let r = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if r.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, r);
        }
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(buffer);
                    Err(Error::ContextPoisoned)
                } else {
                    buffer.release()
                };
                if r.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, r);
            }
        }
        if self.context.is_poisoned() {
            if let Some(module) = self.module.take() {
                std::mem::forget(module);
            }
            if let Some(mapped) = self.mapped.take() {
                std::mem::forget(mapped);
            }
            return combine(result, Err(Error::ContextPoisoned));
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                if let Some(m) = self.module.take() {
                    std::mem::forget(m);
                }
                if let Some(m) = self.mapped.take() {
                    std::mem::forget(m);
                }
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
}
