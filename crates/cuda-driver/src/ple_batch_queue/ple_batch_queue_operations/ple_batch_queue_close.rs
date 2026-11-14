//! Teardown of the PLE batch queue: closes kernel modules and releases device buffers under the context guard, and
//! leaks them instead of freeing when the context is poisoned, so a failed close never double-frees.

use super::{Context, Error, PleBatchQueue, Result, combine};
use crate::CurrentGuard;

impl<'ctx> PleBatchQueue<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        // No queued commands survive a successful compose. A poisoned owner
        // retains vendor/kernel/whole banks and the Driver instead of freeing.
        let guard = self.close_guard(&mut result);
        for module in [self.pack_module.take(), self.module.take()].into_iter().flatten() {
            result = combine(result, close_or_leak(self.context, module, |m| m.close()));
        }
        if let Some(g) = guard {
            result = combine(result, poison_on_error(self.context, g.finish()));
        }
        for slot in &mut self.buffers {
            if let Some(b) = slot.take() {
                result = combine(result, close_or_leak(self.context, b, |b| b.release()));
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        result
    }
    /// Enters the context for the module closes, unless it is already poisoned; an enter failure poisons it.
    fn close_guard(&self, result: &mut Result<()>) -> Option<CurrentGuard<'ctx, 'ctx>> {
        if self.context.is_poisoned() {
            return None;
        }
        match self.context.enter() {
            Ok(g) => Some(g),
            Err(e) => {
                self.context.poisoned.set(true);
                *result = Err(e);
                None
            }
        }
    }
}

/// Closes an owner, or leaks it when the context is poisoned; a failed close poisons the context.
fn close_or_leak<T>(context: &Context<'_>, owner: T, close: impl FnOnce(T) -> Result<()>) -> Result<()> {
    if context.is_poisoned() {
        std::mem::forget(owner);
        return Err(Error::ContextPoisoned);
    }
    poison_on_error(context, close(owner))
}

fn poison_on_error(context: &Context<'_>, r: Result<()>) -> Result<()> {
    if r.is_err() {
        context.poisoned.set(true);
    }
    r
}
