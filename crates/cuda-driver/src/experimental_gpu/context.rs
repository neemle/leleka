//! Loads an experimental Program into a Context: opt-in and pin gates, module load, entry resolution and caching
//! (nothing is published until every entry resolves), plus unload of a failed load and the i32 / i64 argument casts.

use super::{
    Context, DriverResult, Error, LoadedProgram, OptIn, Program, Rc, Result, admit, combine, failure, ffi, invalid,
};

impl Context<'_> {
    /// Opt-in and pin gates, then load and cache the module once. Refuses without touching the driver while the
    /// pin is zero or the mode is off.
    pub(crate) fn experimental_program(&self, program: Program, opt_in: &OptIn) -> Result<LoadedProgram> {
        admit(program, opt_in)?;
        if let Some(loaded) = self.experimental[program as usize].get() {
            return Ok(loaded);
        }
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let api = &self.driver.api;
        let guard = self.enter()?;
        let module = match api.load_kar_levels_module(program.ptx()) {
            Ok(module) => module,
            Err(error) => return Err(failure(error, guard.finish())),
        };
        match resolve_entries(api, module, program) {
            Ok(functions) => {
                // Nothing is published until every entry resolves and the context restore succeeds.
                guard.finish()?;
                let loaded = LoadedProgram { module, functions };
                self.experimental[program as usize].set(Some(loaded));
                Ok(loaded)
            }
            Err(error) => {
                let primary = self.unload_failed(module, error);
                Err(failure(primary, guard.finish()))
            }
        }
    }

    /// Unloads a module whose entries did not all resolve; an unload failure poisons the context. Returns the
    /// resolution failure as the primary error.
    fn unload_failed(&self, module: ffi::ModuleHandle, error: Error) -> Error {
        let api = &self.driver.api;
        let cleanup = api.unload(module);
        if cleanup.is_err() {
            self.poisoned.set(true);
            std::mem::forget(Rc::clone(api));
        }
        combine::<()>(Err(error), cleanup).expect_err("resolution failure is primary")
    }
}

/// Resolves the program's entries in order; the first failure is returned and nothing is kept.
fn resolve_entries(
    api: &ffi::Api,
    module: ffi::ModuleHandle,
    program: Program,
) -> DriverResult<[Option<ffi::FunctionHandle>; 5]> {
    let mut functions = [None; 5];
    for (slot, entry) in functions.iter_mut().zip(program.entries()) {
        *slot = Some(api.kar_levels_function(module, entry.name)?);
    }
    Ok(functions)
}

pub(super) fn i32_of(value: u64) -> Result<i32> {
    i32::try_from(value).or_else(|_| invalid("experimental launch scalar exceeds i32"))
}
pub(super) fn i64_of(value: u64) -> Result<i64> {
    i64::try_from(value).or_else(|_| invalid("experimental launch scalar exceeds i64"))
}
