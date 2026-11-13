//! Functions: `optional_env`.
//! Split out of `config` to keep its files under the line limit.

use super::env;

pub(super) fn optional_env(name: &str) -> Result<Option<String>, env::VarError> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error),
    }
}
