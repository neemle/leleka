//! Loads the KAR level-decode PTX into a Context: pin admission, one cached module, resolution of the decode /
//! multiply / SwiGLU entries (nothing published until all resolve) and unloading of a half-resolved module.

use super::{
    Context, DriverResult, ENTRY_DECODE, ENTRY_MULTIPLY, ENTRY_SWIGLU, Error, KAR_DECODE_LEVELS_PIN,
    KAR_DECODE_LEVELS_PTX, KarDecodeError, KarLevelsKernels, Rc, Result, admit_ptx, combine, failure, ffi,
};
use crate::CurrentGuard;

impl Context<'_> {
    /// Admit the PTX against the pin, then load and cache the module once.
    /// Refuses (`Unpinned`) without touching the driver while the pin is zero.
    pub(crate) fn kar_levels_kernels(&self) -> Result<KarLevelsKernels> {
        if let Some(kernels) = self.kar_levels.get() {
            return Ok(kernels);
        }
        admit_ptx(KAR_DECODE_LEVELS_PTX, &KAR_DECODE_LEVELS_PIN)?;
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let api = &self.driver.api;
        let guard = self.enter()?;
        let module = match api.load_kar_levels_module(KAR_DECODE_LEVELS_PTX) {
            Ok(module) => module,
            Err(error) => return Err(failure(error, guard.finish())),
        };
        match Self::resolve_kar_entries(api, module) {
            Ok((decode, multiply, swiglu)) => {
                // Nothing is published until every entry resolves and the
                // context restore succeeds (a failed pop poisons the context).
                guard.finish()?;
                let kernels = KarLevelsKernels { module, decode, multiply, swiglu };
                self.kar_levels.set(Some(kernels));
                Ok(kernels)
            }
            Err(error) => Err(self.abandon_kar_module(module, error, guard)),
        }
    }

    fn resolve_kar_entries(
        api: &ffi::Api,
        module: ffi::ModuleHandle,
    ) -> DriverResult<(ffi::FunctionHandle, ffi::FunctionHandle, ffi::FunctionHandle)> {
        api.kar_levels_function(module, ENTRY_DECODE)
            .and_then(|decode| api.kar_levels_function(module, ENTRY_MULTIPLY).map(|multiply| (decode, multiply)))
            .and_then(|(decode, multiply)| {
                api.kar_levels_function(module, ENTRY_SWIGLU).map(|swiglu| (decode, multiply, swiglu))
            })
    }

    /// Unload a module whose entries did not all resolve; the resolution failure stays the primary error.
    fn abandon_kar_module(
        &self,
        module: ffi::ModuleHandle,
        error: Error,
        guard: CurrentGuard<'_, '_>,
    ) -> KarDecodeError {
        let api = &self.driver.api;
        let cleanup = api.unload(module);
        if cleanup.is_err() {
            self.poisoned.set(true);
            std::mem::forget(Rc::clone(api));
        }
        let primary = combine::<()>(Err(error), cleanup).expect_err("resolution failure is primary");
        failure(primary, guard.finish())
    }
}
