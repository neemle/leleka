//! The only place of this crate that reads the process environment.

use std::ffi::OsString;

/// The `PATH` of this process (empty when unset), to which the service's OpenVINO folders are prepended.
pub(crate) fn search_path() -> OsString {
    std::env::var_os("PATH").unwrap_or_default()
}
