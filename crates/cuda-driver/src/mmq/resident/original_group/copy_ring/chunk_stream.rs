//! prefill.cpp's `stream_all` (1159-1286) order for a page-locked (registered) expert bank: every expert of every
//! layer of the chunk that the arena cache does not hold is copied, layer by layer in id order, into the copy ring
//! (entry k lands in slot k % ring), whether or not the routing uses it.
//!
//! Two issue modes (`LELEKA_PREFILL_ISSUER`, default `thread`):
//!   * `thread` (the Original's D-5 issuer): a helper thread keeps at most `LELEKA_PREFILL_DEPTH` (2) entries
//!     outstanding on the copy stream, i.e. the host-to-device copy engine stays busy while any other copy of the
//!     compute path (uploads, status readbacks) waits behind at most that many entries (the engine is a FIFO: a
//!     deep queue made every small transfer wait for it). The compute thread only waits for an entry's issue (it
//!     spins until the helper has recorded the entry's `copied` event) before ordering its stream after it.
//!   * `inline`: the calling thread queues entries at every scoped drain (`prefetch_point`, `LELEKA_PREFILL_TOPUP`
//!     entries each) and at the layer ends.
//!
//! While the stream is active the compute path's drains are stream-scoped (`compute_drain`: they wait for the
//! legacy default stream and the compute streams, never for the copy stream). The consumer (the per-layer copy
//! ring) waits for entry k's `copied` event on the compute stream before gathering it and records `used` after;
//! entries a layer does not route are released in order. The copy of entry k waits (device side) for the `used`
//! event of entry k - ring, which the compute thread has recorded before it publishes `consumed`. Same bytes into
//! the same kind of slot, gathered by the same kernels: the layer's products do not change.
//! `LELEKA_PREFILL_COPY_STATS=1` (with LELEKA_BRINGUP_TRACE): per-copy event timing, one PREFILL-COPY line per chunk.
use crate::ffi::BufferHandle;
use crate::ffi::original_stager::Api;
use crate::{Error, Result};
use leleka_model_profile::{MAX_EXPERTS, MAX_LAYERS};
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub(super) layer: u8,
    pub(super) expert: u32,
    /// gate/up/down host ranges (page-locked bank) as copied: the exact pieces back to back, or their 4 KiB-aligned
    /// supersets (claude/ledger, `LELEKA_PREFILL_ALIGNED_COPY`: ~15% faster DMA)
    pub(super) pieces: [(usize, usize); 3],
    /// the exact gate/up/down host ranges (what the consumer gathers)
    pub(super) exact: [(usize, usize); 3],
    /// slot offset each copied piece lands at
    pub(super) dest: [usize; 3],
    /// slot offset each exact piece starts at (dest + the lead inside its superset)
    pub(super) at: [usize; 3],
}
/// LELEKA_PREFILL_COPY_STATS: a timing event before every entry's copies (after its slot wait) and the entry's
/// `copied` event (created with timestamps): their gap is the entry's pure DMA time.
struct Stats {
    starts: Vec<usize>,
    sampled_ns: AtomicU64,
    sampled_bytes: AtomicU64,
    sampled: AtomicU64,
}
struct Core {
    api: Api,
    entries: Vec<Entry>,
    targets: Vec<(BufferHandle, usize)>,
    copied: Vec<usize>,
    used: Vec<usize>,
    /// first entry of every layer (one bound past the last of the largest model)
    layer_start: [usize; LAYER_BOUNDS],
    copy: usize,
    issued: AtomicUsize,
    consumed: AtomicUsize,
    next_layer: AtomicUsize,
    failed: AtomicBool,
    stop: AtomicBool,
    topup: usize,
    /// LELEKA_PREFILL_AHEAD: most entries queued beyond the consumed ones (default: the whole ring)
    ahead: usize,
    /// issuer thread mode: entries outstanding on the copy stream (0 = inline mode)
    depth: usize,
    context: usize,
    calls: AtomicU64,
    bytes: AtomicU64,
    issue_ns: AtomicU64,
    stats: Option<Stats>,
    /// LELEKA_PREFILL_STREAM_JITTER=seed (race hunt): pseudo-random host delays between the copies' enqueues
    jitter: AtomicU64,
}

thread_local! {
    /// The active inline-mode chunk stream of this thread, for `prefetch_point` (the producers have no handle).
    static ACTIVE: RefCell<Option<Arc<Core>>> = const { RefCell::new(None) };
}

/// One chunk's stream and the consumer's cursor (the caller's thread only).
pub(super) struct ChunkStream {
    core: Arc<Core>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Entries of the per-layer first-entry table: one per layer of the largest compiled model, and one past the last.
const LAYER_BOUNDS: usize = MAX_LAYERS as usize + 1;
mod chunk_issuing;
pub(crate) use chunk_issuing::prefetch_point;
mod chunk_stream;
pub(crate) use chunk_stream::CoreParts;
