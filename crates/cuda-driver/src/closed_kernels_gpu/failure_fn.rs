//! Moved out of the parent module by STRA-338: fn failure.

#[allow(unused_imports)]
use super::*;


/// A primary driver failure plus the outcome of the mandatory context restore.
pub(super) fn failure(primary: Error, restore: DriverResult<()>) -> ExperimentalError {
    combine::<()>(Err(primary), restore)
        .expect_err("a primary failure always stays an error")
        .into()
}
