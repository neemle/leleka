//! Marker files that an operator creates to switch a diagnostic A/B arm inside a running engine.
//!
//! The paths come from environment variables read once (through `settings`); the existence of each file is looked at
//! most every 250 ms, so a hot path pays one clock read and some atomic loads.

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const POLL_INTERVAL_MS: u64 = 250;

/// The marker files named by `N` environment variables, and the last look at whether each exists.
pub(crate) struct MarkerFiles<const N: usize> {
    variables: [&'static str; N],
    paths: OnceLock<[Option<PathBuf>; N]>,
    started: OnceLock<Instant>,
    last_look_ms: AtomicU64,
    present: [AtomicBool; N],
}

impl<const N: usize> MarkerFiles<N> {
    /// Marker files named by the variables `variables`; nothing is read until the first use.
    pub(crate) const fn new(variables: [&'static str; N]) -> Self {
        Self {
            variables,
            paths: OnceLock::new(),
            started: OnceLock::new(),
            last_look_ms: AtomicU64::new(u64::MAX),
            present: [const { AtomicBool::new(false) }; N],
        }
    }

    fn paths(&self) -> &[Option<PathBuf>; N] {
        self.paths.get_or_init(|| self.variables.map(|name| crate::settings::var_os(name).map(path_of)))
    }

    /// Whether any of the variables names a file at all (when none does, no file is ever looked at).
    pub(crate) fn any_named(&self) -> bool {
        self.paths().iter().any(Option::is_some)
    }

    /// Whether the file of the variable number `index` existed at the last look (a look is at most every 250 ms).
    pub(crate) fn present(&self, index: usize) -> bool {
        self.look_if_due();
        self.present[index].load(Relaxed)
    }

    /// The existence of every file at the last look.
    pub(crate) fn all_present(&self) -> [bool; N] {
        self.look_if_due();
        std::array::from_fn(|index| self.present[index].load(Relaxed))
    }

    fn look_if_due(&self) {
        if !self.any_named() {
            return;
        }
        let now = self.started.get_or_init(Instant::now).elapsed().as_millis() as u64;
        let last = self.last_look_ms.load(Relaxed);
        if last == u64::MAX || now.saturating_sub(last) >= POLL_INTERVAL_MS {
            self.last_look_ms.store(now, Relaxed);
            for (path, present) in self.paths().iter().zip(&self.present) {
                present.store(path.as_ref().is_some_and(|p| p.exists()), Relaxed);
            }
        }
    }
}

fn path_of(value: OsString) -> PathBuf {
    PathBuf::from(value)
}
