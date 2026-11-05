//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice (7).

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for m in [
            self.pack.take(),
            self.ple.take(),
            self.gr.take(),
            self.stage.take(),
        ]
            .into_iter()
            .flatten()
        {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver()
            }
            result = combine(result, r);
        }
        for b in [self.status.take(), self.stage_scratch.take()]
            .into_iter()
            .flatten()
        {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver()
            }
            result = combine(result, r)
        }
        result
    }
}
