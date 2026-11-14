//! The only place of this crate that reads the process environment: the operator's switches, as typed values.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::OnceLock;

/// `LELEKA_NO_TRIM_FILE`: bring-up A/B inside one engine; no working-set trim while this file exists. Read once.
pub(crate) fn no_trim_file() -> Option<&'static PathBuf> {
    static NO_TRIM_FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    NO_TRIM_FILE.get_or_init(|| std::env::var_os("LELEKA_NO_TRIM_FILE").map(PathBuf::from)).as_ref()
}

/// The `PATH` of this process, when it is set (where `nvidia-smi` is looked for).
pub(crate) fn search_path() -> Option<OsString> {
    std::env::var_os("PATH")
}
