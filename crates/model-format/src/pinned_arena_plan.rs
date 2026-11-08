//! Host-only half of the Original `src/core/pinned.cu` ("the pinned host arena and the parallel expert load"): the
//! shared-file arena header and its admission rules, the page-lock registration plan (whole arena, capped, or sliced
//! registration with its `STRATA_ARENA_PIN_GIB` cap), `fnv1a64`, and the parallel `load_experts_ranges` reader with its
//! per-layer checksums. The OS/CUDA calls (`mmap`, `VirtualAlloc`, `cudaHostRegister`, `mlock`) are the driver's: they
//! are expressed here as callbacks/outcomes so the control flow, notes and error texts are testable on any host.
//!
//! Deviations from the Original, all hardening: layer ranges must lie inside `dst` and must not overlap (the Original
//! trusts the caller); reads use positional I/O (`read_exact_at`) instead of one `FILE*` per thread, which has the same
//! effect (no shared seek position) and reaches the disk with the requested chunk size.

use std::fmt::Write as _;

/// Seed constant exactly as written in pinned.cu (`1469598103934665603`, one digit short of the textbook FNV offset).
pub const FNV_SEED: u64 = 1_469_598_103_934_665_603;
const FNV_PRIME: u64 = 1_099_511_628_211;

// -------------------------------------------------------------------------------- shared arena file

pub const SHARED_ARENA_HEADER_BYTES: u64 = 4096;
pub const SHARED_ARENA_MAGIC: [u8; 16] = *b"STRATA-ARENA-V1\0";

/// `SharedArenaHeader` (72 bytes, host byte order = little endian on every supported target):
/// `char magic[16]; u32 version; u32 header_bytes; u64 arena_bytes; u64 pack_hash; u64 reserved[4]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedArenaHeader {
    pub magic: [u8; 16],
    pub version: u32,
    pub header_bytes: u32,
    pub arena_bytes: u64,
    pub pack_hash: u64,
}
pub const SHARED_ARENA_HEADER_STRUCT_BYTES: usize = 72;

/// What `reserve()` does with the shared file for the current open state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SharedFileAction {
    /// Size 0: `ftruncate(file_bytes)` then `pwrite` this header at offset 0, then map.
    Create { file_bytes: u64, header: SharedArenaHeader },
    /// Existing file with a matching header: map it.
    Reuse { file_bytes: u64 },
}
pub const SHARED_NOTE_MAPPED: &str = "pack hash checked";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinMode {
    /// One `cudaHostRegister` over the whole arena.
    Whole,
    /// Registration capped from the start (`capped`): sliced registration within `cap` bytes.
    Capped { cap: u64 },
    /// The whole range was refused by the driver: sliced registration to the driver's refusal.
    SlicedAfterRefusal,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinDecision {
    pub cap: u64,
    pub cap_why: &'static str,
    pub capped: bool,
}
/// The cap the slice registration ran under: whether one applied, its size in bytes and where it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceLimit<'a> {
    pub is_limited: bool,
    pub limit: u64,
    pub why: &'a str,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlicedPin {
    pub slice_starts: Vec<u64>,
    pub registered_bytes: u64,
    pub registered_slices: u32,
}

// -------------------------------------------------------------------------------- parallel expert load

/// How the expert reads are issued: the worker threads and the bytes per read.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadPlan {
    pub threads: usize,
    pub chunk_bytes: u64,
}

/// The uniform layout of `load_experts`: `layers` ranges of `blobs_per_layer` blobs of `blob_bytes` each.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLayout {
    pub blob_bytes: u64,
    pub blobs_per_layer: u64,
    pub layers: u64,
}

#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    pub seconds: f64,
    pub read_seconds: f64,
    pub copy_seconds: f64,
    pub ok: bool,
    pub error: String,
    pub bytes: u64,
    pub layers: u64,
    pub layer_checksums: Vec<u64>,
}

#[cfg(test)]
mod tests;

mod fnv1a64_fn;
#[allow(unused_imports)]
pub use fnv1a64_fn::arena_lock_enabled;
#[allow(unused_imports)]
pub use fnv1a64_fn::arena_pin_cap_gib;
#[allow(unused_imports)]
use fnv1a64_fn::atoi;
#[allow(unused_imports)]
pub use fnv1a64_fn::decide_pin;
#[allow(unused_imports)]
pub use fnv1a64_fn::fnv1a64;
#[cfg(unix)]
#[allow(unused_imports)]
pub use fnv1a64_fn::open_shared_arena_file;
#[allow(unused_imports)]
pub use fnv1a64_fn::pin_sliced;
#[allow(unused_imports)]
pub use fnv1a64_fn::plan_shared_file;
#[allow(unused_imports)]
pub use fnv1a64_fn::shared_mapping_note;
#[allow(unused_imports)]
pub use fnv1a64_fn::sliced_note;
#[allow(unused_imports)]
pub use fnv1a64_fn::uniform_bounds;
mod expert_parallel_load;
#[cfg(unix)]
#[allow(unused_imports)]
pub use expert_parallel_load::load_experts;
#[cfg(unix)]
#[allow(unused_imports)]
pub use expert_parallel_load::load_experts_ranges;
#[cfg(unix)]
#[allow(unused_imports)]
use expert_parallel_load::read_up_to;
