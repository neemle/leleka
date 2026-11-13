//! Keeping the sealed KAR memfd resident.
//!
//! A sealed memfd is shmem: its 55 GB are charged to `Shmem`, are NOT counted by `MemAvailable`, and are swappable.
//! Page-cache pressure (the Original reading the same KAR file next to the memfd, a shard read, a `cat`) can push
//! them to swap, which turns every PLE row read into a major fault. Three layers defend against it:
//!
//! 1. **Lock** the pages: `mmap` the descriptor read-only and `mlock` it in chunks. Needs `RLIMIT_MEMLOCK` >= the
//!    archive or `CAP_IPC_LOCK`; the plan is decided from the limits first (`plan_lock`) so a host that cannot lock
//!    does not fault 55 GB in for nothing, and the refusal carries the fix (`LimitMEMLOCK=infinity`, `ulimit -l`,
//!    `setcap`).
//! 2. **Detect** swapped pages: the swap of the mapping from `/proc/self/smaps` (exact) and `mincore` (which pages).
//! 3. **Heal**: when pages are found swapped out and the host has the memory, `MADV_POPULATE_READ` brings them back,
//!    rate limited and guarded by the same floors as everything else.
//!
//! The mapping is never dereferenced: it exists only as an address range for `mlock`/`mincore`/`madvise`, so no
//! reference into it can dangle, race with the GPU or fault (a sealed memfd cannot shrink either).

use crate::procfs::{self, ProcStatus};
use serde::Serialize;

pub const CAP_IPC_LOCK_BIT: u64 = 1 << 14;
const PAGE: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LockMode {
    /// Do not lock; still detect and report.
    Off,
    /// Lock when the limits allow it, otherwise report why and fall back to detect + heal (default).
    Try,
    /// Refuse to start without the lock.
    Require,
}

/// What to do about locking, decided from the numbers alone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum LockDecision {
    /// Lock now; `raise_soft_to` first lifts the soft limit to the hard one when that is what it takes.
    Attempt { raise_soft_to: Option<u64> },
    /// Locking is switched off.
    Off,
    /// The limits cannot cover the archive.
    Insufficient { need: u64, soft: u64, hard: u64, advice: Vec<String> },
}

/// How a lock attempt ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum LockOutcome {
    Locked {
        bytes: u64,
    },
    /// Some chunks locked before the kernel (or the guard) said stop.
    Partial {
        locked: u64,
        wanted: u64,
        why: String,
    },
    NotAttempted {
        why: String,
    },
}

/// The swap state of the mapping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Residency {
    pub mapping_bytes: u64,
    /// `Swap:` of the mapping in `/proc/self/smaps` (shmem pages in swap).
    pub swapped_bytes: u64,
    /// `Rss:` of the mapping (pages in this process's page tables; grows when the lock/populate runs).
    pub rss_bytes: u64,
    /// `Locked:` of the mapping.
    pub locked_bytes: u64,
}

/// A byte range `(offset, len)` of the archive mapping.
pub type Span = (u64, u64);

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use archive_mapping::FdMapping;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use page_locking::{PageLocking, SharedPageLocking};

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod archive_mapping;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod page_locking;

#[cfg(test)]
mod tests;

mod lock_mode;
#[allow(unused_imports)]
pub use lock_mode::*;
