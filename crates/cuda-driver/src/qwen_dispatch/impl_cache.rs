//! Moved out of the parent module by STRA-338: impl Cache, impl Backend_for_Context, fn restore, fn registered, fn execute, fn prepare_pair.

#[allow(unused_imports)]
use super::*;

impl Cache {
    pub(in super::super) fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| Cell::new(None)),
        }
    }
}
impl Backend for Context<'_> {
    fn poisoned(&self) -> bool {
        self.poisoned.get() || self.handle.is_none()
    }
    fn poison(&self) {
        self.poisoned.set(true);
    }
    fn retain_driver(&self) {
        std::mem::forget(Rc::clone(&self.driver.api));
    }
    fn push(&self) -> Result<()> {
        self.driver
            .api
            .push(self.handle.ok_or(Error::ContextPoisoned)?)
    }
    fn restore(&self) -> Result<()> {
        self.driver.api.pop().and_then(|h| {
            if Some(h) == self.handle {
                Ok(())
            } else {
                Err(Error::UnexpectedContext)
            }
        })
    }
    fn load(&self, asset: &Asset) -> Result<ffi::ModuleHandle> {
        self.driver.api.load_qwen_module(asset)
    }
    fn resolve(
        &self,
        module: ffi::ModuleHandle,
        operation: Operation,
    ) -> Result<ffi::FunctionHandle> {
        self.driver.api.qwen_function(module, operation)
    }
    fn unload(&self, module: ffi::ModuleHandle) -> Result<()> {
        self.driver.api.unload(module)
    }
    fn launch(
        &self,
        kernel: ffi::FunctionHandle,
        operation: Operation,
        arguments: &mut Arguments,
    ) -> Result<()> {
        self.driver.api.launch_qwen(kernel, operation, arguments)
    }
    fn synchronize(&self) -> Result<()> {
        self.driver.api.synchronize()
    }
}

pub(super) fn restore<B: Backend>(backend: &B) -> Result<()> {
    let result = backend.restore();
    if result.is_err() {
        backend.poison();
        backend.retain_driver();
    }
    result
}
pub(super) fn registered<B: Backend>(backend: &B, cache: &Cache, asset: &Asset) -> Result<FixedKernel> {
    let slot = &cache.slots[asset.operation as usize];
    if let Some(kernel) = slot.get() {
        return Ok(kernel);
    }
    let module = backend.load(asset)?;
    match backend.resolve(module, asset.operation) {
        Ok(function) => {
            let kernel = FixedKernel { module, function };
            // Nothing is published until every required entry resolves. GR
            // v1 has exactly one entry per operation, independently cached.
            slot.set(Some(kernel));
            Ok(kernel)
        }
        Err(error) => {
            let cleanup = backend.unload(module);
            if cleanup.is_err() {
                backend.poison();
                backend.retain_driver();
            }
            combine(Err(error), cleanup)
        }
    }
}
pub(super) fn execute<B: Backend>(
    backend: &B,
    cache: &Cache,
    asset: &Asset,
    mut arguments: Arguments,
) -> Result<()> {
    if backend.poisoned() {
        return Err(Error::ContextPoisoned);
    }
    asset.validate(asset.operation)?;
    if arguments.operation() != asset.operation {
        return Err(Error::InvalidQwenShape);
    }
    backend.push()?;
    let kernel = match registered(backend, cache, asset) {
        Ok(kernel) => kernel,
        Err(error) => return combine(Err(error), restore(backend)),
    };
    let launch = backend.launch(kernel.function, asset.operation, &mut arguments);
    // A failed launch can report earlier asynchronous work. Always sync every
    // attempted launch; preserve launch -> sync -> restoration precedence.
    let sync = backend.synchronize();
    if sync.is_err() {
        backend.poison();
        backend.retain_driver();
    }
    let pop = restore(backend);
    if sync.is_err() || pop.is_err() {
        std::mem::forget(arguments);
    }
    combine(combine(launch, sync), pop)
}

/// Initialize a closed pair without publishing either new slot or launching
/// work until both entries resolve and context restoration succeeds.
pub(super) fn prepare_pair<B: Backend>(backend: &B, cache: &Cache, assets: [&Asset; 2]) -> Result<()> {
    if backend.poisoned() {
        return Err(Error::ContextPoisoned);
    }
    for asset in assets {
        asset.validate(asset.operation)?;
    }
    backend.push()?;
    let mut pending = [None; 2];
    let mut result = Ok(());
    for (i, asset) in assets.into_iter().enumerate() {
        if cache.slots[asset.operation as usize].get().is_some() {
            continue;
        }
        let module = match backend.load(asset) {
            Ok(module) => module,
            Err(error) => {
                result = Err(error);
                break;
            }
        };
        match backend.resolve(module, asset.operation) {
            Ok(function) => pending[i] = Some(FixedKernel { module, function }),
            Err(error) => {
                let cleanup = backend.unload(module);
                if cleanup.is_err() {
                    backend.poison();
                    backend.retain_driver();
                }
                result = combine(Err(error), cleanup);
                break;
            }
        }
    }
    if result.is_err() {
        for kernel in pending.into_iter().flatten() {
            if backend.poisoned() {
                backend.retain_driver();
                continue;
            }
            let cleanup = backend.unload(kernel.module);
            if cleanup.is_err() {
                backend.poison();
                backend.retain_driver();
            }
            result = combine(result, cleanup);
        }
        return combine(result, restore(backend));
    }
    restore(backend)?;
    for (asset, kernel) in assets.into_iter().zip(pending) {
        if let Some(kernel) = kernel {
            cache.slots[asset.operation as usize].set(Some(kernel));
        }
    }
    Ok(())
}
