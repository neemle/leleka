//! The only place of this crate that reads the process environment: the operator's switches, as typed values.

use std::ffi::OsString;
use std::path::PathBuf;

/// `LELEKA_NO_TRIM_FILE`: bring-up A/B inside one engine; no working-set trim while this file exists.
pub(crate) fn no_trim_file() -> Option<PathBuf> {
    std::env::var_os("LELEKA_NO_TRIM_FILE").map(PathBuf::from)
}

/// The `PATH` of this process, when it is set (where `nvidia-smi` is looked for).
pub(crate) fn search_path() -> Option<OsString> {
    std::env::var_os("PATH")
}
