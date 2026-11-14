//! Methods of `Context`: `unload_projections`, `unload_projection_slot`, `unload_q5_kernels`, `unload_q6_kernels` an...
//! Methods of `CurrentGuard`: `finish`, `restore`. Implements `Drop for Context`, `Drop for CurrentGuard`.

use super::{Context, CurrentGuard, Error, FixedOperation, ProjectionKernels, Rc, Result, combine};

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
            result = combine(result, self.unload_projection_slot(kernels));
        }
        result
    }
    fn unload_projection_slot(&self, kernels: ProjectionKernels) -> Result<()> {
        if self.poisoned.get() {
            std::mem::forget(Rc::clone(&self.driver.api));
            return Ok(());
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                std::mem::forget(Rc::clone(&self.driver.api));
                return Err(error);
            }
        };
        let unload = combine(self.driver.api.unload(kernels.module), guard.finish());
        if unload.is_err() {
            self.poisoned.set(true);
            std::mem::forget(Rc::clone(&self.driver.api));
        }
        unload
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
        let modules = std::mem::take(self.retained.window_modules.get_mut());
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
    fn unload_grouped_down(&self) -> Result<()> {
        let swiglu_and_iq4 = combine(
            self.unload_kernel(FixedOperation::GroupedSwiglu),
            self.unload_kernel(FixedOperation::GroupedDownIq4),
        );
        combine(swiglu_and_iq4, self.unload_kernel(FixedOperation::GroupedDownQ2))
    }
    fn unload_grouped_gate_up(&self) -> Result<()> {
        let iq3_iq2 =
            combine(self.unload_kernel(FixedOperation::GroupedIq3), self.unload_kernel(FixedOperation::GroupedIq2));
        let with_iq3s = combine(iq3_iq2, self.unload_kernel(FixedOperation::GroupedIq3S));
        let with_iq4xs = combine(with_iq3s, self.unload_kernel(FixedOperation::GroupedIq4Xs));
        let with_iq3s_nc4 = combine(with_iq4xs, self.unload_kernel(FixedOperation::GroupedIq3SNc4));
        combine(with_iq3s_nc4, self.unload_kernel(FixedOperation::GroupedIq4XsNc4))
    }
    fn unload_projection_and_gr(&self) -> Result<()> {
        let projections = combine(self.unload_projections(), self.unload_qwen_kernels());
        combine(projections, self.unload_kernel(FixedOperation::GrReadFinite))
    }
    fn unload_vector_kernels(&self) -> Result<()> {
        let vector_matvec =
            combine(self.unload_kernel(FixedOperation::VectorAdd), self.unload_kernel(FixedOperation::Matvec));
        combine(vector_matvec, combine(self.unload_q5_kernels(), self.unload_q6_kernels()))
    }
    pub(super) fn destroy(&mut self) -> Result<()> {
        // Fixed teardown order; shared poison suppresses the second native unload.
        let grouped_down_unload = self.unload_grouped_down();
        let gate_up = self.unload_grouped_gate_up();
        let projections = self.unload_projection_and_gr();
        let kernels = combine(gate_up, projections);
        let unload = combine(grouped_down_unload, combine(kernels, self.unload_vector_kernels()));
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
            if Some(popped) == self.context.handle { Ok(()) } else { Err(Error::UnexpectedContext) }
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
