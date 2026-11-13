//! Functions: `driver_error`.
//! Split out of `original_mtp_verified_adapter` to keep its files under the line limit.

use super::Error;

pub(super) fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match error {
        leleka_cuda_driver::Error::ContextMismatch => Error::IdentityMismatch,
        leleka_cuda_driver::Error::InvalidQwenShape
        | leleka_cuda_driver::Error::InvalidSize
        | leleka_cuda_driver::Error::InvalidProjectionShape => Error::InvalidDimension,
        leleka_cuda_driver::Error::BudgetExceeded | leleka_cuda_driver::Error::HostAllocation => Error::InputAllocation,
        leleka_cuda_driver::Error::UnsupportedQwenOperation => {
            Error::Unsupported(super::super::contract::Stage::Session)
        }
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        _ => Error::CudaExecution,
    }
}
