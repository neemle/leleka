//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill (5).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut first = Ok(());
        for module in &mut self.modules {
            if let Some(m) = module.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(m);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(m.close(), g.finish()),
                        Err(e) => {
                            self.context.poison();
                            std::mem::forget(m);
                            Err(e)
                        }
                    }
                };
                if r.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                first = combine(first, r);
            }
        }
        for b in [&mut self.status, &mut self.tmp] {
            if let Some(b) = b.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                first = combine(first, r);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        first
    }
}
