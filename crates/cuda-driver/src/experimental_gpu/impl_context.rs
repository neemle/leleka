//! Moved out of the parent module by STRA-338: impl Context, fn i32_of, fn i64_of.

#[allow(unused_imports)]
use super::*;


impl Context<'_> {
    /// Opt-in and pin gates, then load and cache the module once. Refuses without touching the driver while the
    /// pin is zero or the mode is off.
    pub(crate) fn experimental_program(
        &self,
        program: Program,
        opt_in: &OptIn,
    ) -> Result<LoadedProgram> {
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
        let mut functions = [None; 5];
        let mut resolved: DriverResult<()> = Ok(());
        for (slot, entry) in functions.iter_mut().zip(program.entries()) {
            match api.kar_levels_function(module, entry.name) {
                Ok(function) => *slot = Some(function),
                Err(error) => {
                    resolved = Err(error);
                    break;
                }
            }
        }
        match resolved {
            Ok(()) => {
                // Nothing is published until every entry resolves and the context restore succeeds.
                guard.finish()?;
                let loaded = LoadedProgram { module, functions };
                self.experimental[program as usize].set(Some(loaded));
                Ok(loaded)
            }
            Err(error) => {
                let cleanup = api.unload(module);
                if cleanup.is_err() {
                    self.poisoned.set(true);
                    std::mem::forget(Rc::clone(api));
                }
                let primary =
                    combine::<()>(Err(error), cleanup).expect_err("resolution failure is primary");
                Err(failure(primary, guard.finish()))
            }
        }
    }
}

pub(super) fn i32_of(value: u64) -> Result<i32> {
    i32::try_from(value).or_else(|_| invalid("experimental launch scalar exceeds i32"))
}
pub(super) fn i64_of(value: u64) -> Result<i64> {
    i64::try_from(value).or_else(|_| invalid("experimental launch scalar exceeds i64"))
}
