//! Diagnostic dump of the recurrent state a request starts from and ends on (`LELEKA_Q4_STATE_DIR`): for the Qwen4
//! self-consistency runs, to tell the state the prefill left from the state the decode window commits.
//!
//! Every settle writes, per GDN layer slot `L`, `<dir>/s<n>-L<L>-{base,after}-{state,hist}.f32` (little-endian f32),
//! and the PLE history as `s<n>-ple-{base,after}.f32`; `n` counts the settles of the process. Inert unless the
//! variable is set.
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static SETTLES: AtomicUsize = AtomicUsize::new(0);

/// The directory the dump goes to, `None` when the probe is off.
pub(super) fn directory() -> Option<PathBuf> {
    std::env::var_os("LELEKA_Q4_STATE_DIR").map(PathBuf::from)
}

/// The number of the settle being dumped (call once per settle).
pub(super) fn next_settle() -> usize {
    SETTLES.fetch_add(1, Ordering::Relaxed)
}

/// Write `values` as little-endian f32 to `<dir>/s<settle>-<name>.f32`.
pub(super) fn dump(directory: &std::path::Path, settle: usize, name: &str, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    let path = directory.join(format!("s{settle}-{name}.f32"));
    std::fs::write(&path, bytes).unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
}
