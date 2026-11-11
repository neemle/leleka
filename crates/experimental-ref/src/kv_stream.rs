//! KV streaming (`--kv-resident N`): the planner arithmetic of `layer.cpp` (`kv_plan`, `qsa_state_bytes`,
//! the pinned host-copy size) and the in-graph CLOCK residency resolver of `kv_stream.cu`, as a CPU oracle.
//!
//! A streamed QSA layer keeps its authoritative K/V in pinned host memory in the identity layout; VRAM holds
//! `n_slots` pages (one page = one indexer block = 4 cells) and the page table becomes a residency map:
//! `page_table[block]` = the slot holding it, `-1` = not resident, `-2` = claimed by the current resolve call.
//! `resolve` makes every block a batch of selections names resident: hits take the call's epoch and their
//! reference bit, misses are claimed once and given a victim slot by a second-chance sweep that never takes a
//! slot the call uses. [`StreamMap::resolve`] is a faithful sequential model of the kernel's three phases.
//!
//! What is *not* deterministic on the device: the order in which threads append to the miss list (phase 1).
//! The model takes it as input ([`MissOrder`]); every other effect (victim choice, hand movement, table
//! updates, counters) is a function of that order. The emulated-kernel test feeds the order the device-text run
//! actually produced.
//!
//! EXPERIMENTAL: streaming is off by default (`kv_resident == 0` keeps every cell in VRAM) and unqualified in
//! this port.

use crate::cache::PoolSet;
use crate::layout::{KvFormat, QsaShapes, StreamFormat, kv_block_bytes, kv_pool_bytes, stream_runs};

/// Threads of the resolve block: the sweep looks at `RT` consecutive slots per iteration.
pub const RT: usize = 1024;
/// `kKvCtlInts`: `[0]` epoch `[1]` hand `[2]` misses of the last call `[3]` overflow; u64 at `[4]` misses,
/// `[6]` lookups, `[8]` calls.
pub const CTL_INTS: usize = 16;
/// `qsa_kv_resident_min()`: one verify window's selections must fit at once.
pub const KV_RESIDENT_MIN: i64 = 20480;
/// `qsa_step_bytes()`: four int32.
pub const STEP_BYTES: u64 = 16;

// ------------------------------------------------------------------------------------------ planner

/// `QsaState::kv_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamMode {
    /// Every page in VRAM, identity page table, no host copy.
    Resident = 0,
    /// Streamed: authoritative K/V in the host copy, `slots` pages in VRAM, a residency map.
    Streamed = 1,
    /// A ring (the MTP drafter's window): pages at `block % slots`, host copy for a resume.
    Ring = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPlan {
    pub mode: StreamMode,
    pub pages: i64,
    pub slots: i64,
    pub pooled_rows: i64,
}

/// `STRATA_KV_RING_OFF` / `STRATA_KV_MAIN_OFF`: A/B switches that keep a state fully resident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanSwitches {
    pub ring_off: bool,
    pub main_off: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// Fewer slots than the resolve block: the sweep would take one slot twice (`kv_stream_resolve` guard).
    TooFewSlots,
    /// More distinct blocks in one call than slots (the `n_q x (cap / page_size + 2)` bound).
    CallTooLarge,
    /// A block's scale run must be a multiple of 16 bytes (`kv_stream_resolve` guard).
    ScaleRunAlignment,
    /// A supplied miss order is not a permutation of the blocks the call misses.
    BadMissOrder,
    /// An id names a block outside the page table.
    BlockOutOfRange,
    /// The format cannot stream (hybrid K8V4).
    NotStreamable,
}

// ------------------------------------------------------------------------------------ the resolver

/// Order in which the device threads appended the missed blocks of phase 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MissOrder {
    /// Sequential walk: query-major, ascending id (what a single thread would append).
    Canonical,
    /// The order observed on a device (or emulated) run; must be a permutation of the missed blocks.
    Observed(Vec<i32>),
}

/// The selections of one resolve call: `ids` is `[n_q][cap]` ascending cell ids, the width of query `q` is
/// `steps[q * 4 + 3]`, and `page_size` cells make one block.
#[derive(Clone, Copy, Debug)]
pub struct ResolveBatch<'a> {
    pub ids: &'a [i32],
    pub steps: &'a [i32],
    pub query_count: usize,
    pub capacity: usize,
    pub page_size: i32,
}

/// The blocks `[b0, b1)` a ring restore copies, and the ring's slot count.
#[derive(Clone, Copy, Debug)]
pub struct RingSpan {
    pub first_block: usize,
    pub end_block: usize,
    pub slot_count: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveReport {
    pub epoch: i32,
    pub hand: i32,
    /// Distinct blocks that were not resident when the call began.
    pub misses: usize,
    /// Misses that received a slot (== `misses` unless the call overflowed).
    pub placed: usize,
    /// Block lookups of the call (consecutive ids of one block count once).
    pub lookups: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub misses: u64,
    pub lookups: u64,
    pub calls: u64,
    pub overflow: bool,
}

/// `KvStreamMap`: the residency state, all int32 arrays of the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamMap {
    pub page_table: Vec<i32>,
    pub slot_block: Vec<i32>,
    pub slot_stamp: Vec<i32>,
    pub slot_ref: Vec<i32>,
    pub ctl: [i32; CTL_INTS],
    pub miss_block: Vec<i32>,
    pub miss_slot: Vec<i32>,
}

#[cfg(test)]
mod tests;

mod map_bytes;
#[allow(unused_imports)]
pub use map_bytes::*;
mod residency_map;
#[allow(unused_imports)]
pub use residency_map::*;
