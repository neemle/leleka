//! The only place of this crate that reads the process environment: the operator's switches, as typed values.

use std::path::PathBuf;

/// `LELEKA_SPLIT_LOG` is set: print the split-prefill timing line after each pass.
pub(crate) fn split_log_enabled() -> bool {
    std::env::var_os("LELEKA_SPLIT_LOG").is_some()
}

/// `LELEKA_OPENVINO_ROOT`: the OpenVINO runtime folder, when the operator names one.
pub fn openvino_root() -> Option<PathBuf> {
    std::env::var_os("LELEKA_OPENVINO_ROOT").map(PathBuf::from)
}
