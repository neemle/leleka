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
    /// first entry of every layer (49 bounds)
    layer_start: [usize; 49],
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
impl Core {
    fn ring(&self) -> usize {
        self.targets.len()
    }
    fn layer_end(&self, layer: u8) -> usize {
        self.layer_start[usize::from(layer) + 1]
    }
    fn limit(&self, wanted: usize) -> usize {
        wanted
            .min(self.entries.len())
            .min(self.consumed.load(Ordering::Acquire) + self.ring().min(self.ahead))
    }
    /// Inline mode: enqueue entries until `wanted` (never past the ring: entry k - ring must be consumed first).
    fn issue_until(&self, wanted: usize) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            return Err(Error::ContextPoisoned);
        }
        let limit = self.limit(wanted);
        while self.issued.load(Ordering::Relaxed) < limit {
            let k = self.issued.load(Ordering::Relaxed);
            let result = self.issue(k);
            if result.is_err() {
                self.failed.store(true, Ordering::Release);
                return result;
            }
            self.issued.store(k + 1, Ordering::Release);
        }
        Ok(())
    }
    /// Make sure entry `k` has been enqueued (its `copied` event recorded) before the compute stream waits for it.
    fn need(&self, k: usize) -> Result<()> {
        if self.depth == 0 {
            return self.issue_until(k + 1);
        }
        let started = Instant::now();
        while self.issued.load(Ordering::Acquire) <= k {
            if self.failed.load(Ordering::Acquire) || started.elapsed() > Duration::from_secs(60) {
                self.failed.store(true, Ordering::Release);
                return Err(Error::ContextPoisoned);
            }
            std::thread::yield_now();
        }
        Ok(())
    }
    /// Inline mode only: queue ahead up to `wanted`.
    fn want(&self, wanted: usize) -> Result<()> {
        if self.depth == 0 { self.issue_until(wanted) } else { Ok(()) }
    }
    fn entry_bytes(&self, k: usize) -> u64 {
        self.entries[k].pieces.iter().map(|p| p.1 as u64).sum()
    }
    /// Fold entry `k`'s DMA time into the sample when its events completed.
    fn harvest(&self, k: usize, wait: bool) {
        let Some(stats) = &self.stats else { return };
        let slot = k % self.ring();
        let done = if wait {
            self.api.event_sync(self.copied[slot]).is_ok()
        } else {
            self.api.event_query(self.copied[slot]).unwrap_or(false)
        };
        if done && let Ok(ms) = self.api.event_elapsed_ms(stats.starts[slot], self.copied[slot]) {
            stats.sampled_ns.fetch_add((f64::from(ms) * 1e6) as u64, Ordering::Relaxed);
            stats.sampled_bytes.fetch_add(self.entry_bytes(k), Ordering::Relaxed);
            stats.sampled.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn issue(&self, k: usize) -> Result<()> {
        let jitter = self.jitter.load(Ordering::Relaxed);
        if jitter != 0 {
            let mut x = jitter;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.jitter.store(x, Ordering::Relaxed);
            if x % 5 == 0 {
                std::thread::sleep(Duration::from_micros(x >> 8 & 0x3ff));
            }
        }
        let started = Instant::now();
        let entry = self.entries[k];
        let slot = k % self.ring();
        if k >= self.ring() {
            self.harvest(k - self.ring(), false);
            // the slot's previous entry was gathered (or released) on the compute stream
            self.api.wait(self.copy, self.used[slot])?;
        }
        if let Some(stats) = &self.stats {
            self.api.record(stats.starts[slot], self.copy)?;
        }
        let (target, capacity) = self.targets[slot];
        let mut copied_bytes = 0usize;
        for (piece, &(address, length)) in entry.pieces.iter().enumerate() {
            let end = entry.dest[piece].checked_add(length).ok_or(Error::InvalidSize)?;
            if end > capacity {
                return Err(Error::InvalidSize);
            }
            self.api.copy_raw(target.checked_subspan(capacity, entry.dest[piece], length)?, address, length, self.copy)?;
            self.calls.fetch_add(1, Ordering::Relaxed);
            copied_bytes += length;
        }
        self.bytes.fetch_add(copied_bytes as u64, Ordering::Relaxed);
        let recorded = self.api.record(self.copied[slot], self.copy);
        self.issue_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        recorded
    }
    /// The issuer thread: keep `depth` entries outstanding, never past the ring.
    fn issuer(&self) {
        if self.api.worker_enter(self.context).is_err() {
            self.failed.store(true, Ordering::Release);
            return;
        }
        let mut idle = 0u32;
        while !self.stop.load(Ordering::Acquire) {
            let k = self.issued.load(Ordering::Relaxed);
            if k >= self.entries.len() {
                break;
            }
            let ready = k < self.limit(k + 1)
                && (k < self.depth || self.api.event_query(self.copied[(k - self.depth) % self.ring()]).unwrap_or(false));
            if !ready {
                idle += 1;
                if idle < 200 {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(Duration::from_micros(20));
                }
                continue;
            }
            idle = 0;
            if self.issue(k).is_err() {
                self.failed.store(true, Ordering::Release);
                break;
            }
            self.issued.store(k + 1, Ordering::Release);
        }
        let _ = self.api.worker_leave(self.context);
    }
}

thread_local! {
    /// The active inline-mode chunk stream of this thread, for `prefetch_point` (the producers have no handle).
    static ACTIVE: RefCell<Option<Arc<Core>>> = const { RefCell::new(None) };
}

/// Called by `Api::synchronize` while a chunk stream is active, right before a compute drain waits: inline mode
/// queues the next `topup` entries (never past the ring). The caller's Context is current. No-op otherwise.
pub(crate) fn prefetch_point() {
    ACTIVE.with(|active| {
        let Some(core) = active.borrow().clone() else { return };
        let _ = core.issue_until(core.issued.load(Ordering::Relaxed) + core.topup);
    });
}

/// One chunk's stream and the consumer's cursor (the caller's thread only).
pub(super) struct ChunkStream {
    core: Arc<Core>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl ChunkStream {
    /// `entries` in stream order (layers ascending, experts ascending within a layer, from `first` to 48);
    /// `targets` the ring slots; `copied`/`used` one raw event per slot (created by the caller on this Context);
    /// `starts` the per-slot timing events of LELEKA_PREFILL_COPY_STATS (empty without it); `context` the raw
    /// context token for the issuer thread.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start(
        api: Api,
        copy: usize,
        first: u8,
        entries: Vec<Entry>,
        targets: Vec<(BufferHandle, usize)>,
        copied: Vec<usize>,
        used: Vec<usize>,
        starts: Vec<usize>,
        topup: usize,
        context: usize,
    ) -> Result<Self> {
        if targets.is_empty() || copied.len() != targets.len() || used.len() != targets.len() || first >= 48
            || !(starts.is_empty() || starts.len() == targets.len())
        {
            return Err(Error::InvalidProjectionShape);
        }
        if entries.windows(2).any(|w| (w[0].layer, w[0].expert) >= (w[1].layer, w[1].expert))
            || entries.iter().any(|e| e.layer < first || e.layer >= 48 || e.expert >= 512)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let mut layer_start = [0usize; 49];
        let mut k = 0usize;
        for (layer, start) in layer_start.iter_mut().enumerate() {
            while k < entries.len() && usize::from(entries[k].layer) < layer {
                k += 1;
            }
            *start = k;
        }
        let env_number = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
        let threaded = std::env::var("LELEKA_PREFILL_ISSUER").map_or(true, |v| v != "inline");
        let depth = if threaded && targets.len() > 1 {
            (match crate::compute_drain::issue_depth_override() {
                0 => env_number("LELEKA_PREFILL_DEPTH").unwrap_or(2),
                n => n,
            })
            .clamp(1, targets.len() - 1)
        } else {
            0
        };
        let core = Arc::new(Core {
            api,
            entries,
            targets,
            copied,
            used,
            layer_start,
            copy,
            issued: AtomicUsize::new(layer_start[usize::from(first)]),
            consumed: AtomicUsize::new(layer_start[usize::from(first)]),
            next_layer: AtomicUsize::new(usize::from(first)),
            failed: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            topup: topup.max(1),
            ahead: env_number("LELEKA_PREFILL_AHEAD").unwrap_or(usize::MAX).max(1),
            depth,
            context,
            calls: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            issue_ns: AtomicU64::new(0),
            stats: (!starts.is_empty()).then(|| Stats {
                starts,
                sampled_ns: AtomicU64::new(0),
                sampled_bytes: AtomicU64::new(0),
                sampled: AtomicU64::new(0),
            }),
            jitter: AtomicU64::new(env_number("LELEKA_PREFILL_STREAM_JITTER").unwrap_or(0) as u64),
        });
        let thread = if depth > 0 {
            let shared = Arc::clone(&core);
            Some(
                std::thread::Builder::new()
                    .name("leleka-expert-issuer".into())
                    .spawn(move || shared.issuer())
                    .map_err(|_| Error::HostAllocation)?,
            )
        } else {
            ACTIVE.with(|active| *active.borrow_mut() = Some(Arc::clone(&core)));
            None
        };
        Ok(Self { core, thread })
    }
    pub(super) fn next_layer_is(&self, layer: u8) -> bool {
        self.core.next_layer.load(Ordering::Relaxed) == usize::from(layer)
    }
    /// Whether entry `k` copies exactly these gate/up/down byte ranges.
    pub(super) fn entry_matches(&self, k: usize, parts: [&[u8]; 3]) -> bool {
        self.core.entries.get(k).is_some_and(|e| {
            e.exact.iter().zip(parts).all(|(&(a, n), p)| a == p.as_ptr() as usize && n == p.len())
        })
    }
    /// Slot offsets of entry `k`'s exact gate/up/down pieces.
    pub(super) fn entry_at(&self, k: usize) -> Result<[usize; 3]> {
        self.core.entries.get(k).map(|e| e.at).ok_or(Error::InvalidProjectionShape)
    }
    /// Entry index of `expert` in `layer`, if the stream carries it (not arena-resident).
    pub(super) fn entry(&self, layer: u8, expert: u32) -> Option<usize> {
        let (a, b) = (self.core.layer_start[usize::from(layer)], self.core.layer_start[usize::from(layer) + 1]);
        self.core.entries[a..b].binary_search_by_key(&expert, |e| e.expert).ok().map(|i| a + i)
    }
    /// Release (record `used`, consume) every entry before `upto` in order on `compute`.
    fn release_until(&mut self, upto: usize, compute: usize) -> Result<()> {
        let core = &self.core;
        while core.consumed.load(Ordering::Relaxed) < upto {
            let k = core.consumed.load(Ordering::Relaxed);
            // its copy is queued before its release is ordered after it
            core.need(k)?;
            let slot = k % core.ring();
            core.api.wait(compute, core.copied[slot])?;
            core.api.record(core.used[slot], compute)?;
            // `used` is recorded before the entry counts as consumed: the copy of k + ring may then wait for it
            core.consumed.store(k + 1, Ordering::Release);
        }
        Ok(())
    }
    /// The ring's look-ahead for the cursor's layer: queue entries up to the ring's capacity, within the layer.
    pub(super) fn stage_ahead(&mut self, k: usize) -> Result<()> {
        let layer = self.core.entries.get(k).ok_or(Error::InvalidProjectionShape)?.layer;
        let end = self.core.layer_end(layer);
        self.core.want(end)
    }
    /// Make entry `k` ready on `compute`: its slot and the slot's byte capacity.
    pub(super) fn acquire(&mut self, k: usize, compute: usize) -> Result<(BufferHandle, usize)> {
        self.release_until(k, compute)?;
        if self.core.consumed.load(Ordering::Relaxed) != k {
            return Err(Error::InvalidProjectionShape);
        }
        self.stage_ahead(k)?;
        self.core.need(k)?;
        let slot = k % self.core.ring();
        self.core.api.wait(compute, self.core.copied[slot])?;
        Ok(self.core.targets[slot])
    }
    /// The gather of entry `k` (the cursor) is enqueued on `compute`: mark its slot used.
    pub(super) fn consumed(&mut self, k: usize, compute: usize) -> Result<()> {
        if self.core.consumed.load(Ordering::Relaxed) != k || self.core.issued.load(Ordering::Acquire) <= k {
            return Err(Error::InvalidProjectionShape);
        }
        let slot = k % self.core.ring();
        self.core.api.record(self.core.used[slot], compute)?;
        self.core.consumed.store(k + 1, Ordering::Release);
        Ok(())
    }
    /// The layer's last routed expert was gathered: release its remaining entries and move to the next layer.
    pub(super) fn finish_layer(&mut self, layer: u8, compute: usize) -> Result<()> {
        if !self.next_layer_is(layer) {
            return Err(Error::InvalidProjectionShape);
        }
        let end = self.core.layer_end(layer);
        self.release_until(end, compute)?;
        self.core.next_layer.store(usize::from(layer) + 1, Ordering::Relaxed);
        // inline mode: the next layer's first entries go into the freed slots now (device-side waits on `used`)
        self.core.want(self.core.issued.load(Ordering::Relaxed) + self.core.topup)?;
        Ok(())
    }
    /// Deactivate: no producer prefetches into these slots after this; the issuer thread is stopped and joined.
    /// The caller drains the copy stream.
    pub(super) fn stop(&mut self) -> Result<()> {
        self.core.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            if active.as_ref().is_some_and(|a| Arc::ptr_eq(a, &self.core)) {
                *active = None;
            }
        });
        if self.core.failed.load(Ordering::Acquire) { Err(Error::ContextPoisoned) } else { Ok(()) }
    }
    /// After the copy stream drained: one PREFILL-COPY line (entries, calls, bytes, DMA GB/s of the sampled entries).
    pub(super) fn report(&self, stream_ms: f64) {
        let core = &self.core;
        let issued = core.issued.load(Ordering::Acquire);
        for k in issued.saturating_sub(core.ring())..issued {
            core.harvest(k, true);
        }
        let (gbps, n) = core.stats.as_ref().map_or((0.0, 0), |s| {
            let ns = s.sampled_ns.load(Ordering::Relaxed);
            let rate = if ns > 0 { s.sampled_bytes.load(Ordering::Relaxed) as f64 / ns as f64 } else { 0.0 };
            (rate, s.sampled.load(Ordering::Relaxed))
        });
        let calls = core.calls.load(Ordering::Relaxed);
        let bytes = core.bytes.load(Ordering::Relaxed);
        crate::bringup_trace!(
            "PREFILL-COPY mode={} entries={issued} calls={calls} bytes={bytes} avg_call={} dma_gbps={gbps:.1} sampled={n} issue_ms={:.1} stream_ms={stream_ms:.1} avg_gbps_over_stream={:.1} blocking: {}",
            if core.depth > 0 { "thread" } else { "inline" },
            bytes.checked_div(calls).unwrap_or(0),
            core.issue_ns.load(Ordering::Relaxed) as f64 / 1e6,
            if stream_ms > 0.0 { bytes as f64 / (stream_ms * 1e6) } else { 0.0 },
            crate::compute_drain::take_blocking_report()
        );
    }
    pub(super) fn api(&self) -> &Api {
        &self.core.api
    }
}
impl Drop for ChunkStream {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
