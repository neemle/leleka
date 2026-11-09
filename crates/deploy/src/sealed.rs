//! The sealed KAR archive, made by the service itself (no helper process, no Python).
//!
//! `leleka run` copies the archive once into an irrevocably sealed `memfd` and keeps it for its whole life, so an
//! engine restart does not copy 55 GB again. The engine refuses anything but a regular, unlinked file of the
//! pinned length with `WRITE | GROW | SHRINK | SEAL` seals (`InheritedKarArchive::open`). The descriptor is
//! `CLOEXEC` in the supervisor and reaches only the engine: the supervisor hands a duplicate to `leleka
//! exec-inherit` as standard input, and that shim moves it to a descriptor number >= 3 without close-on-exec and
//! `exec`s the engine, which reopens it through `/proc/self/fd/N`.
#[cfg(target_os = "linux")]
pub use linux::*;

/// What `leleka seal-exec` was asked to do.
#[derive(Debug, PartialEq, Eq)]
pub struct SealExecPlan {
    pub file: std::path::PathBuf,
    pub expect_bytes: Option<u64>,
    /// Copy only the extents the serve path reads (`memfd_extents: ple_only`, experimental).
    pub sparse_ple: bool,
    pub command: Vec<String>,
}

pub const PLACEHOLDER: &str = "{FD}";

#[cfg(target_os = "linux")]
mod linux;

#[cfg(test)]
mod tests;

mod exec_arguments;
pub use exec_arguments::{archive_serve_extents, parse_seal_exec, substitute};

mod single_copy;
pub use single_copy::{ALLOW_FULL_MEMFD_ENV, SINGLE_COPY_SLACK_BYTES, single_copy_verdict};

#[cfg(not(target_os = "linux"))]
mod unsupported_host;
#[cfg(not(target_os = "linux"))]
pub use unsupported_host::*;
