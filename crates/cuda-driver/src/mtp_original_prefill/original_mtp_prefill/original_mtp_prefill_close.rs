//! Methods of `OriginalMtpPrefill`: `close`, `close_inner`, `close_module`, `release_buffer`.
//! Split out of `original_mtp_prefill` to keep its files under the line limit.

use super::{Context, DeviceBuffer, Error, Mod, OriginalMtpPrefill, Result, combine};

impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let context = self.context;
        let mut first = Ok(());
        for module in &mut self.modules {
            if let Some(m) = module.take() {
                first = combine(first, Self::close_module(context, m));
            }
        }
        for b in [&mut self.status, &mut self.tmp] {
            if let Some(b) = b.take() {
                first = combine(first, Self::release_buffer(context, b));
            }
        }
        if context.is_poisoned() {
            context.retain_driver();
        }
        first
    }
    fn close_module(context: &Context<'_>, m: Mod) -> Result<()> {
        let r = if context.is_poisoned() {
            std::mem::forget(m);
            Err(Error::ContextPoisoned)
        } else {
            match context.enter() {
                Ok(g) => combine(m.close(), g.finish()),
                Err(e) => {
                    context.poison();
                    std::mem::forget(m);
                    Err(e)
                }
            }
        };
        if r.is_err() {
            context.poison();
            context.retain_driver();
        }
        r
    }
    fn release_buffer(context: &Context<'_>, b: DeviceBuffer<'ctx>) -> Result<()> {
        if context.is_poisoned() {
            std::mem::forget(b);
            return Err(Error::ContextPoisoned);
        }
        b.release()
    }
}
