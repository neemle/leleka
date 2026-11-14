//! Ordered teardown of OriginalMtpScalarPrefill: closes graphs, stream, modules, device buffers and mapped memory,
//! poisoning the context and leaking resources the device may still touch when a step fails.

use super::{Context, DeviceBuffer, Error, Module, OriginalGpuStream, OriginalMtpScalarPrefill, Rc, Result, combine};

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let context = self.context;
        let mut primary = Ok(());
        if let Some(graphs) = self.graphs.take() {
            primary = combine(primary, graphs.close());
        }
        if let Some(stream) = self.stream.take() {
            primary = combine(primary, Self::close_stream(context, stream));
        }
        for module in &mut self.modules {
            if let Some(m) = module.take() {
                primary = combine(primary, Self::close_module(context, m));
            }
        }
        let original = self.original_layout.is_some();
        for b in [&mut self.scratch, &mut self.records, &mut self.status] {
            if let Some(b) = b.take() {
                primary = combine(primary, Self::release_shared(context, original, b));
            }
        }
        if let Some(m) = self.mapped.borrow_mut().take() {
            primary = combine(primary, Self::close_mapped(context, m));
        }
        self.finish_host(context);
        primary
    }
    fn finish_host(&mut self, context: &Context<'_>) {
        self.retained = None;
        if context.is_poisoned() {
            std::mem::forget(std::mem::take(&mut self.pending_host));
        } else {
            self.pending_host.clear();
        }
        if context.is_poisoned() {
            context.retain_driver();
        }
    }
    fn close_stream(context: &Context<'_>, stream: OriginalGpuStream<'ctx>) -> Result<()> {
        let r = stream.close();
        if r.is_err() {
            context.poison();
            context.retain_driver();
        }
        r
    }
    fn close_module(context: &Context<'_>, m: Rc<Module>) -> Result<()> {
        let r = if context.is_poisoned() {
            std::mem::forget(m);
            Err(Error::ContextPoisoned)
        } else {
            match context.enter() {
                Ok(g) => {
                    combine(Rc::try_unwrap(m).map_err(|_| Error::InvalidQwenShape).and_then(Module::close), g.finish())
                }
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
    fn release_shared(context: &Context<'_>, original: bool, b: Rc<DeviceBuffer<'ctx>>) -> Result<()> {
        if context.is_poisoned() {
            std::mem::forget(b);
            return Err(Error::ContextPoisoned);
        }
        match Rc::try_unwrap(b) {
            Ok(b) => b.release(),
            Err(b) if original => {
                drop(b);
                Ok(())
            }
            Err(_) => Err(Error::InvalidQwenShape),
        }
    }
    fn close_mapped(context: &Context<'_>, mut m: super::super::mapped_records::MappedOwner) -> Result<()> {
        let result = if context.is_poisoned() {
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
        if result.is_err() {
            context.poison();
            context.retain_driver();
        }
        result
    }
}
