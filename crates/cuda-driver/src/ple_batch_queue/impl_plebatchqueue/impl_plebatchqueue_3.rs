//! Moved out of the parent module by STRA-338: impl PleBatchQueue (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> PleBatchQueue<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        // No queued commands survive a successful compose. A poisoned owner
        // retains vendor/kernel/whole banks and the Driver instead of freeing.
        let guard = if self.context.is_poisoned() {
            None
        } else {
            match self.context.enter() {
                Ok(g) => Some(g),
                Err(e) => {
                    self.context.poisoned.set(true);
                    result = Err(e);
                    None
                }
            }
        };
        for module in [self.pack_module.take(), self.module.take()]
            .into_iter()
            .flatten()
        {
            let close = if self.context.is_poisoned() {
                std::mem::forget(module);
                Err(Error::ContextPoisoned)
            } else {
                module.close()
            };
            if close.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, close);
        }
        if let Some(g) = guard {
            let pop = g.finish();
            if pop.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, pop);
        }
        for slot in &mut self.buffers {
            if let Some(b) = slot.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                if close.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, close);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        result
    }
}
