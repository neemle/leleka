//! The only place the run configuration reads the process environment (`STRATA_*`): one reader, so the keys the
//! operator can set are all asked here and a test can see where they enter. Separate from `config` for that reason.

use std::ffi::OsString;

use super::env;

/// The value of the variable; `Ok(None)` when it is unset, an error when it is set but not valid Unicode.
pub(super) fn optional_env(name: &str) -> Result<Option<String>, env::VarError> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The value of the variable as an OS string (a path); `None` when it is unset.
pub(super) fn optional_env_os(name: &str) -> Option<OsString> {
    env::var_os(name)
}
