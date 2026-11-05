//! Moved out of the parent module by STRA-338: impl OriginalMtpScalarPrefill (5).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut primary = Ok(());
        if let Some(graphs) = self.graphs.take() {
            primary = combine(primary, graphs.close());
        }
        if let Some(stream) = self.stream.take() {
            let r = stream.close();
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            primary = combine(primary, r);
        }
        for module in &mut self.modules {
            if let Some(m) = module.take() {
                let r = if self.context.is_poisoned() {
                    std::mem::forget(m);
                    Err(Error::ContextPoisoned)
                } else {
                    match self.context.enter() {
                        Ok(g) => combine(
                            Rc::try_unwrap(m)
                                .map_err(|_| Error::InvalidQwenShape)
                                .and_then(Module::close),
                            g.finish(),
                        ),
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
                primary = combine(primary, r);
            }
        }
        for b in [&mut self.scratch, &mut self.records, &mut self.status] {
            if let Some(b) = b.take() {
                primary = combine(
                    primary,
                    if self.context.is_poisoned() {
                        std::mem::forget(b);
                        Err(Error::ContextPoisoned)
                    } else {
                        match Rc::try_unwrap(b) {
                            Ok(b) => b.release(),
                            Err(b) => {
                                if self.original_layout.is_some() {
                                    drop(b);
                                    Ok(())
                                } else {
                                    Err(Error::InvalidQwenShape)
                                }
                            }
                        }
                    },
                );
            }
        }
        if let Some(mut m) = self.mapped.borrow_mut().take() {
            let result = if self.context.is_poisoned() {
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
            if result.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            primary = combine(primary, result);
        }
        self.retained = None;
        if self.context.is_poisoned() {
            std::mem::forget(std::mem::take(&mut self.pending_host));
        } else {
            self.pending_host.clear();
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        primary
    }
}
