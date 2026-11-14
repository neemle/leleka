//! Functions: `failure`.
//! Split out of `closed_kernels_gpu` to keep its files under the line limit.

use super::{DriverResult, Error, ExperimentalError, combine};

/// A primary driver failure plus the outcome of the mandatory context restore.
pub(super) fn failure(primary: Error, restore: DriverResult<()>) -> ExperimentalError {
    combine::<()>(Err(primary), restore).expect_err("a primary failure always stays an error").into()
}
