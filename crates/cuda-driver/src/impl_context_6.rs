//! Moved out of the parent module by STRA-338: impl Context (6), impl Drop_for_Context, impl CurrentGuard, impl Drop_for_CurrentGuard.

#[allow(unused_imports)]
use super::*;

impl Context<'_> {
    pub(super) fn unload_projections(&self) -> Result<()> {
        let mut result = self.unload_kernel(FixedOperation::CommonQuantize);
        if result.is_err() {
            std::mem::forget(Rc::clone(&self.driver.api));
        }
        for slot in &self.projection_kernels {
            let Some(kernels) = slot.take() else {
                continue;
            };
            if self.poisoned.get() {
                std::mem::forget(Rc::clone(&self.driver.api));
                continue;
            }
            let guard = match self.enter() {
                Ok(guard) => guard,
                Err(error) => {
                    self.poisoned.set(true);
                    std::mem::forget(Rc::clone(&self.driver.api));
                    result = combine(result, Err(error));
                    continue;
                }
            };
            let unload = combine(self.driver.api.unload(kernels.module), guard.finish());
            if unload.is_err() {
                self.poisoned.set(true);
                std::mem::forget(Rc::clone(&self.driver.api));
            }
            result = combine(result, unload);
        }
        result
    }
    pub(super) fn unload_q5_kernels(&self) -> Result<()> {
        self.unload_pair(&self.q5_k_kernel)
    }
    pub(super) fn unload_q6_kernels(&self) -> Result<()> {
        self.unload_pair(&self.q6_k_kernel)
    }
    /// Consume the context and report destruction failure. Borrows prevent
    /// closing a context while a device buffer can still be used.
    pub fn close(mut self) -> Result<()> {
        self.destroy()
    }
    /// The shared verify-window modules: unloaded (current context) once no bank holds them; a module a live
    /// bank still shares is left to that bank's own unload.
    pub(super) fn unload_window_modules(&mut self) -> Result<()> {
        let modules = std::mem::take(self.window_modules.get_mut());
        if modules.is_empty() {
            return Ok(());
        }
        if self.is_poisoned() {
            std::mem::forget(modules);
            return Err(Error::ContextPoisoned);
        }
        let guard = self.enter()?;
        let mut result = Ok(());
        for (_, module, _) in modules {
            if let Ok(module) = Rc::try_unwrap(module) {
                result = combine(result, module.close());
            }
        }
        combine(result, guard.finish())
    }
    pub(super) fn destroy(&mut self) -> Result<()> {
        // Fixed teardown order; shared poison suppresses the second native unload.
        let grouped_down_unload = combine(
            combine(
                self.unload_kernel(FixedOperation::GroupedSwiglu),
                self.unload_kernel(FixedOperation::GroupedDownIq4),
            ),
            self.unload_kernel(FixedOperation::GroupedDownQ2),
        );
        let unload = combine(
            grouped_down_unload,
            combine(
                combine(
                    combine(
                        combine(
                            combine(
                                combine(
                                    combine(
                                        self.unload_kernel(FixedOperation::GroupedIq3),
                                        self.unload_kernel(FixedOperation::GroupedIq2),
                                    ),
                                    self.unload_kernel(FixedOperation::GroupedIq3S),
                                ),
                                self.unload_kernel(FixedOperation::GroupedIq4Xs),
                            ),
                            self.unload_kernel(FixedOperation::GroupedIq3SNc4),
                        ),
                        self.unload_kernel(FixedOperation::GroupedIq4XsNc4),
                    ),
                    combine(
                        combine(self.unload_projections(), self.unload_qwen_kernels()),
                        self.unload_kernel(FixedOperation::GrReadFinite),
                    ),
                ),
                combine(
                    combine(
                        self.unload_kernel(FixedOperation::VectorAdd),
                        self.unload_kernel(FixedOperation::Matvec),
                    ),
                    combine(self.unload_q5_kernels(), self.unload_q6_kernels()),
                ),
            ),
        );
        let unload = combine(unload, self.unload_kar_levels());
        let unload = combine(unload, self.unload_experimental());
        let unload = combine(unload, self.unload_window_modules());
        if let Some(handle) = self.handle.take() {
            // cuCtxDestroy accepts an owned non-current context. Pushing here
            // would add a stack entry for a handle invalidated by destruction.
            let result = self.driver.api.destroy(handle);
            if result.is_err() {
                std::mem::forget(Rc::clone(&self.driver.api));
            }
            if result.is_ok() {
                self.allocated.set(0);
            }
            combine(unload, result)
        } else {
            unload
        }
    }
}
impl Drop for Context<'_> {
    fn drop(&mut self) {
        let _ = self.destroy();
    }
}
impl CurrentGuard<'_, '_> {
    pub(super) fn finish(mut self) -> Result<()> {
        self.restore()
    }
    pub(super) fn restore(&mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let result = self.context.driver.api.pop().and_then(|popped| {
            if Some(popped) == self.context.handle {
                Ok(())
            } else {
                Err(Error::UnexpectedContext)
            }
        });
        if result.is_err() {
            self.context.poisoned.set(true);
        }
        result
    }
}
impl Drop for CurrentGuard<'_, '_> {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}
