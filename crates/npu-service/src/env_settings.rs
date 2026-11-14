//! The only place `leleka-npu-service` reads the process environment.
//!
//! * `LELEKA_NPU_PROFILE`: when it is set (to anything), the service prints its profile report (time per phase of
//!   the products it ran) to standard error when the client closes the protocol.

/// Was the profile report asked for (`LELEKA_NPU_PROFILE` set to any value)?
pub fn profile_report_requested() -> bool {
    std::env::var_os("LELEKA_NPU_PROFILE").is_some()
}
