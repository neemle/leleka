//! Moved out of the parent module by STRA-338: impl OriginalGdnPromptDevice (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalGdnPromptDevice<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        for b in self
            .history
            .iter_mut()
            .filter_map(Option::take)
            .chain(self.scratch.take())
        {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            };
            result = combine(result, r);
        }
        if let Some(m) = self.stage.take() {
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
            result = combine(result, r);
        }
        if let Some(b) = self.batch.take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(b);
                Err(Error::ContextPoisoned)
            } else {
                b.close()
            };
            result = combine(result, r);
        }
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver()
        }
        result
    }
}
