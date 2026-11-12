//! One explicit experimental loaded provider, on its CUDA owner thread.
//! Cache mappings publish only after synchronized scatter + decode + finite readback.
#![allow(dead_code)]
use super::contract::{Error, Result};
use crate::model_binding::qwen4exp_input::{BindingIdentity, PLE_ROWS};
use crate::model_binding::qwen4exp_kar_ple::{KarPleBinding, KarRowPacket, KarRowReader};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::thread::JoinHandle;
const CACHE_BYTES: usize = 64 * 1024 * 1024;
const SLOTS: u32 = (CACHE_BYTES / 64) as u32;
const OUTPUT_BYTES: usize = 16 * 160 * 4;
/// One update record of the scatter: slot (4) + packet payload (50) + partition (2).
const UPDATE_RECORD_BYTES: usize = 56;
/// A token has sixteen rows, so at most sixteen of them miss.
const MAX_MISSES: usize = 16;
#[derive(Clone, Copy)]
struct Entry {
    slot: u32,
    age: u64,
}
/// Row numbers are dense small integers: SipHash costs more than the rest of a chunk's lookups together.
#[derive(Default)]
struct RowHasher(u64);
type RowMap<V> = HashMap<u64, V, BuildHasherDefault<RowHasher>>;
/// The rows the device cache holds, with a recency queue so the least recently used rows are found without scanning
/// the map. `order` holds `(age, row)` items in non-decreasing age (every age change pushes the new item at the back;
/// ages only grow). An item is live when the map still holds the row at exactly that age; an older item of a row that
/// was touched since, or of an evicted row, is stale and skipped (stale items at the front are dropped, the rest by
/// `compact_if_loose`). A row has exactly one live item. Finding the oldest `n` rows therefore reads the front of the
/// queue, not the ~1M entries of a full cache.
#[derive(Default)]
struct Residents {
    map: RowMap<Entry>,
    order: VecDeque<(u64, u64)>,
    /// Items `oldest` examined, summed over calls (tests bound it).
    #[cfg(test)]
    examined: std::sync::atomic::AtomicUsize,
}
/// A chunk's PLE rows resolved to cache slots (`KarPleCache::stage_batch`): the update records the device must
/// scatter and the slot of every row, plus the mapping changes `commit` publishes once the device has accepted them.
pub(super) struct KarPleStaged {
    updates: Vec<u8>,
    slots: Vec<u32>,
    inserts: Vec<(u64, u32, Option<u64>)>,
    next_slot: u32,
    stamp: u64,
}
/// Rows of a chunk against the cache map: the slot of every row the cache holds (its age refreshed to `stamp`), and
/// the distinct rows it lacks with, per position, which of them the position names (`u32::MAX` placeholder in `slots`).
struct Lookup {
    slots: Vec<u32>,
    miss_rows: Vec<u64>,
    pending: Vec<(u32, u32)>,
}
/// One row of a gather the cache lacks: its position in the 16 rows, the slot it gets and the row evicted from that
/// slot.
struct PlannedMiss {
    at: usize,
    row: u64,
    slot: u32,
    victim: Option<u64>,
}
struct GatherPlan {
    misses: Vec<PlannedMiss>,
    selected: [u32; 16],
    next_slot: u32,
}
struct Miss {
    row: u64,
    slot: u32,
    victim: Option<u64>,
    payload: [u8; 50],
    part: u16,
}
/// Threads of the read-ahead: the positional reads are latency-bound (three random pages per row), not CPU-bound.
const AHEAD_THREADS: usize = 24;
/// Packets read ahead and not used yet are dropped past this many (a chunk of 8192 tokens is 131,072 rows).
const AHEAD_KEEP: usize = 1 << 20;
/// The packets of the rows a chunk about to be read will miss, fetched on a thread of their own while the chunk
/// before it computes. A packet is a function of the archive's bytes only, so reading it early changes nothing the
/// device sees; a failed read-ahead is dropped and the rows are read at their use, which reports the error as before.
#[derive(Default)]
struct Ahead {
    reader: Option<Arc<KarRowReader>>,
    reader_failed: bool,
    pending: Option<JoinHandle<Vec<(u64, KarRowPacket)>>>,
    ready: RowMap<KarRowPacket>,
}
/// The decoded values of a window row gathered ahead of its window (`gather_ahead`), until the window takes them.
struct AheadRow {
    rows: [u64; 16],
    values: Box<[f32]>,
}
/// Rows gathered ahead and not taken yet are dropped past this many (a window has at most 8 rows).
const AHEAD_ROWS_KEEP: usize = 16;
pub(crate) struct KarPleCache<'ctx> {
    ahead: Ahead,
    ahead_rows: Vec<AheadRow>,
    /// Window rows `LELEKA_PLE_ON_CHAIN=verify` compared with a direct gather.
    verified: u64,
    context: &'ctx Context<'ctx>,
    cache: DeviceBuffer<'ctx>,
    books: DeviceBuffer<'ctx>,
    slots: DeviceBuffer<'ctx>,
    output: DeviceBuffer<'ctx>,
    /// Staging for the scatter's update records, one buffer per miss count (`scratch[k - 1]` holds `k * 56` bytes):
    /// the scatter's layout names the exact byte length of its update block, so one buffer of the largest size would
    /// be refused, and a buffer allocated and freed on every token costs a `cuMemAlloc` and a `cuMemFree` (which also
    /// waits for the whole device).
    scratch: Vec<DeviceBuffer<'ctx>>,
    binding: BindingIdentity,
    archive: [u8; 32],
    profile: [u8; 32],
    entries: Residents,
    next_slot: u32,
    age: u64,
    failed: bool,
}

/// Row-level parity probe against the Original's `strata_next_kar_ple_probe`
/// (gpu/kar/src/kar_ple_cpu_probe.cpp). Test-only: it admits a plain file path
/// through the same `VerifiedKarPleArtifact::verify` + pinned profile as
/// production, but does not touch the sealed-fd admission.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod row_parity_probe;

#[cfg(test)]
mod slot_tests;

#[cfg(test)]
mod lru_tests;

mod scratch_bytes;
#[allow(unused_imports)]
use scratch_bytes::assign_slots;
#[allow(unused_imports)]
use scratch_bytes::lookup_rows;
#[allow(unused_imports)]
use scratch_bytes::plan_gather;
#[allow(unused_imports)]
use scratch_bytes::scratch_bytes;
mod publish_gather;
#[allow(unused_imports)]
use publish_gather::ahead_enabled;
#[allow(unused_imports)]
use publish_gather::publish_gather;
mod ahead_rows;
mod kar_ple_cache_methods;
