//! Teardown of the prompt device: closes kernel modules and releases buffers under the context guard, leaking them
//! (and poisoning the context) when the context is already unusable, so a failed close cannot free live GPU memory.

use super::{Context, DeviceBuffer, Error, KernelModule, OriginalPromptDevice, Result, combine};

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let context = self.context;
        let mut result = Ok(());
        for m in [self.pack.take(), self.ple.take(), self.gr.take(), self.stage.take()].into_iter().flatten() {
            result = combine(result, close_module(context, m));
        }
        for b in [self.status.take(), self.stage_scratch.take()].into_iter().flatten() {
            result = combine(result, release_owner(context, b));
        }
        result
    }
}

fn poison_on_error(context: &Context<'_>, r: Result<()>) -> Result<()> {
    if r.is_err() {
        context.poison();
        context.retain_driver()
    }
    r
}

/// A kernel module closes under the context guard, or leaks when the context is unusable; a failure poisons.
fn close_module(context: &Context<'_>, m: KernelModule) -> Result<()> {
    let r = if context.is_poisoned() {
        std::mem::forget(m);
        Err(Error::ContextPoisoned)
    } else {
        match context.enter() {
            Ok(g) => combine(m.close(), g.finish()),
            Err(e) => {
                std::mem::forget(m);
                Err(e)
            }
        }
    };
    poison_on_error(context, r)
}

fn release_owner<'ctx>(context: &Context<'ctx>, b: DeviceBuffer<'ctx>) -> Result<()> {
    let r = if context.is_poisoned() {
        std::mem::forget(b);
        Err(Error::ContextPoisoned)
    } else {
        b.release()
    };
    poison_on_error(context, r)
}
