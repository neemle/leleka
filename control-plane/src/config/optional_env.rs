//! Moved out of the parent module by STRA-338: fn optional_env.

#[allow(unused_imports)]
use super::*;

pub(super) fn optional_env(name: &str) -> Result<Option<String>, env::VarError> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error),
    }
}
