//! The only place of this crate that reads the process environment.

/// `LELEKA_NPU_PROFILE` is set: print the service's profile report when it exits.
pub fn profile_report_enabled() -> bool {
    std::env::var_os("LELEKA_NPU_PROFILE").is_some()
}
