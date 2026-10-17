//! prefill.cpp's `stream_all` (1159-1286) order for a page-locked (registered) expert bank: every expert of every
//! layer of the chunk that the arena cache does not hold is copied, layer by layer in id order, into the copy ring
//! (entry k lands in slot k % ring), whether or not the routing uses it.
//!
//! The copies are enqueued on the calling thread (the copy stream waits device-side for a slot's `used` event, so
//! queueing never blocks the host). While the stream is active the compute path's drains are stream-scoped
//! (`compute_drain`: they wait for the legacy default stream and the compute streams, never for the copy stream),
//! and every such drain first tops the copy queue up by `LELEKA_PREFILL_TOPUP` (48) entries (`prefetch_point`,
//! called by `Api::synchronize`), so the next layers' experts arrive under the mixers' kernels. The consumer (the
//! per-layer copy ring) waits for entry k's `copied` event on the compute stream before gathering it and records
//! `used` after; entries a layer does not route are released in order. Same bytes into the same kind of slot,
//! gathered by the same kernels: the layer's products do not change.
//! `LELEKA_PREFILL_COPY_STATS=1` (with LELEKA_BRINGUP_TRACE): per-copy event timing, one PREFILL-COPY line per chunk.
use crate::ffi::BufferHandle;
use crate::ffi::original_stager::Api;
use crate::{Error, Result};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub(super) layer: u8,
    pub(super) expert: u32,
    /// gate/up/down host ranges (page-locked bank), copied back to back into the slot
    pub(super) pieces: [(usize, usize); 3],
}
/// LELEKA_PREFILL_COPY_STATS: a timing event before every entry's copies (after its slot wait) and the entry's
/// `copied` event (created with timestamps): their gap is the entry's pure DMA time.
struct Stats {
    starts: Vec<usize>,
    sampled_ms: Cell<f64>,
    sampled_bytes: Cell<u64>,
    sampled: Cell<u64>,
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
    issued: Cell<usize>,
    consumed: Cell<usize>,
    next_layer: Cell<u8>,
    failed: Cell<bool>,
    topup: usize,
    /// LELEKA_PREFILL_AHEAD: most entries queued beyond the consumed ones (default: the whole ring)
    ahead: usize,
    calls: Cell<u64>,
    bytes: Cell<u64>,
    issue_time: Cell<Duration>,
    stats: Option<Stats>,
    /// LELEKA_PREFILL_STREAM_JITTER=seed (race hunt): pseudo-random host delays between the copies' enqueues
    jitter: Cell<u64>,
}
impl Core {
    fn ring(&self) -> usize {
        self.targets.len()
    }
    fn layer_end(&self, layer: u8) -> usize {
        self.layer_start[usize::from(layer) + 1]
    }
    /// Enqueue entries until `limit` (never past the ring: entry k - ring must be consumed first).
    fn issue_until(&self, limit: usize) -> Result<()> {
        if self.failed.get() {
            return Err(Error::ContextPoisoned);
        }
        let limit = limit.min(self.entries.len()).min(self.consumed.get() + self.ring().min(self.ahead));
        while self.issued.get() < limit {
            let k = self.issued.get();
            let result = self.issue(k);
            if result.is_err() {
                self.failed.set(true);
                return result;
            }
            self.issued.set(k + 1);
        }
        Ok(())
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
            stats.sampled_ms.set(stats.sampled_ms.get() + f64::from(ms));
            stats.sampled_bytes.set(stats.sampled_bytes.get() + self.entry_bytes(k));
            stats.sampled.set(stats.sampled.get() + 1);
        }
    }
    fn issue(&self, k: usize) -> Result<()> {
        let jitter = self.jitter.get();
        if jitter != 0 {
            let mut x = jitter;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.jitter.set(x);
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
        let mut offset = 0usize;
        for (address, length) in entry.pieces {
            let end = offset.checked_add(length).ok_or(Error::InvalidSize)?;
            if end > capacity {
                return Err(Error::InvalidSize);
            }
            self.api.copy_raw(target.checked_subspan(capacity, offset, length)?, address, length, self.copy)?;
            self.calls.set(self.calls.get() + 1);
            offset = end;
        }
        self.bytes.set(self.bytes.get() + offset as u64);
        let recorded = self.api.record(self.copied[slot], self.copy);
        self.issue_time.set(self.issue_time.get() + started.elapsed());
        recorded
    }
}

thread_local! {
    /// The active chunk stream of this thread, for `prefetch_point` (the producers have no schedule handle).
    static ACTIVE: RefCell<Option<Rc<Core>>> = const { RefCell::new(None) };
}

/// Called by `Api::synchronize` while a chunk stream is active, right before a compute drain waits: queue the
/// next `topup` entries (never past the ring: entry k - ring must be consumed first). The caller's Context is
/// current. No-op without an active stream.
pub(crate) fn prefetch_point() {
    ACTIVE.with(|active| {
        let Some(core) = active.borrow().clone() else { return };
        let _ = core.issue_until(core.issued.get() + core.topup);
    });
}

/// One chunk's stream and the consumer's cursor (the caller's thread only).
pub(super) struct ChunkStream {
    core: Rc<Core>,
}
impl ChunkStream {
    /// `entries` in stream order (layers ascending, experts ascending within a layer, from `first` to 48);
    /// `targets` the ring slots; `copied`/`used` one raw event per slot (created by the caller on this Context);
    /// `starts` the per-slot timing events of LELEKA_PREFILL_COPY_STATS (empty without it).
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
        let core = Rc::new(Core {
            api,
            entries,
            targets,
            copied,
            used,
            layer_start,
            copy,
            issued: Cell::new(layer_start[usize::from(first)]),
            consumed: Cell::new(layer_start[usize::from(first)]),
            next_layer: Cell::new(first),
            failed: Cell::new(false),
            topup: topup.max(1),
            ahead: std::env::var("LELEKA_PREFILL_AHEAD").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(usize::MAX).max(1),
            calls: Cell::new(0),
            bytes: Cell::new(0),
            issue_time: Cell::new(Duration::ZERO),
            jitter: Cell::new(std::env::var("LELEKA_PREFILL_STREAM_JITTER").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)),
            stats: (!starts.is_empty()).then(|| Stats {
                starts,
                sampled_ms: Cell::new(0.0),
                sampled_bytes: Cell::new(0),
                sampled: Cell::new(0),
            }),
        });
        ACTIVE.with(|active| *active.borrow_mut() = Some(Rc::clone(&core)));
        Ok(Self { core })
    }
    pub(super) fn next_layer_is(&self, layer: u8) -> bool {
        self.core.next_layer.get() == layer
    }
    /// Whether entry `k` copies exactly these gate/up/down byte ranges.
    pub(super) fn entry_matches(&self, k: usize, parts: [&[u8]; 3]) -> bool {
        self.core.entries.get(k).is_some_and(|e| {
            e.pieces.iter().zip(parts).all(|(&(a, n), p)| a == p.as_ptr() as usize && n == p.len())
        })
    }
    /// Entry index of `expert` in `layer`, if the stream carries it (not arena-resident).
    pub(super) fn entry(&self, layer: u8, expert: u32) -> Option<usize> {
        let (a, b) = (self.core.layer_start[usize::from(layer)], self.core.layer_start[usize::from(layer) + 1]);
        self.core.entries[a..b].binary_search_by_key(&expert, |e| e.expert).ok().map(|i| a + i)
    }
    /// Release (record `used`, consume) every entry before `upto` in order on `compute`.
    fn release_until(&mut self, upto: usize, compute: usize) -> Result<()> {
        let core = &self.core;
        while core.consumed.get() < upto {
            let k = core.consumed.get();
            // its copy is queued before its release is ordered after it
            core.issue_until(k + 1)?;
            let slot = k % core.ring();
            core.api.wait(compute, core.copied[slot])?;
            core.api.record(core.used[slot], compute)?;
            core.consumed.set(k + 1);
        }
        Ok(())
    }
    /// The ring's look-ahead for the cursor's layer: queue entries up to the ring's capacity, within the layer.
    pub(super) fn stage_ahead(&mut self, k: usize) -> Result<()> {
        let layer = self.core.entries.get(k).ok_or(Error::InvalidProjectionShape)?.layer;
        let end = self.core.layer_end(layer);
        self.core.issue_until(end)
    }
    /// Make entry `k` ready on `compute`: its slot and the slot's byte capacity.
    pub(super) fn acquire(&mut self, k: usize, compute: usize) -> Result<(BufferHandle, usize)> {
        self.release_until(k, compute)?;
        if self.core.consumed.get() != k {
            return Err(Error::InvalidProjectionShape);
        }
        self.stage_ahead(k)?;
        let slot = k % self.core.ring();
        self.core.api.wait(compute, self.core.copied[slot])?;
        Ok(self.core.targets[slot])
    }
    /// The gather of entry `k` (the cursor) is enqueued on `compute`: mark its slot used.
    pub(super) fn consumed(&mut self, k: usize, compute: usize) -> Result<()> {
        if self.core.consumed.get() != k || self.core.issued.get() <= k {
            return Err(Error::InvalidProjectionShape);
        }
        let slot = k % self.core.ring();
        self.core.api.record(self.core.used[slot], compute)?;
        self.core.consumed.set(k + 1);
        Ok(())
    }
    /// The layer's last routed expert was gathered: release its remaining entries and move to the next layer.
    pub(super) fn finish_layer(&mut self, layer: u8, compute: usize) -> Result<()> {
        if !self.next_layer_is(layer) {
            return Err(Error::InvalidProjectionShape);
        }
        let end = self.core.layer_end(layer);
        self.release_until(end, compute)?;
        self.core.next_layer.set(layer + 1);
        // the next layer's first entries go into the freed slots now (device-side waits on `used`)
        self.core.issue_until(self.core.issued.get() + self.core.topup)?;
        Ok(())
    }
    /// Deactivate: no producer prefetches into these slots after this. The caller drains the copy stream.
    pub(super) fn stop(&mut self) -> Result<()> {
        ACTIVE.with(|active| {
            let mut active = active.borrow_mut();
            if active.as_ref().is_some_and(|a| Rc::ptr_eq(a, &self.core)) {
                *active = None;
            }
        });
        if self.core.failed.get() { Err(Error::ContextPoisoned) } else { Ok(()) }
    }
    /// After the copy stream drained: one PREFILL-COPY line (entries, calls, bytes, DMA GB/s of the sampled entries).
    pub(super) fn report(&self, stream_ms: f64) {
        let core = &self.core;
        let issued = core.issued.get();
        for k in issued.saturating_sub(core.ring())..issued {
            core.harvest(k, true);
        }
        let (gbps, n) = core.stats.as_ref().map_or((0.0, 0), |s| {
            let rate = if s.sampled_ms.get() > 0.0 { s.sampled_bytes.get() as f64 / (s.sampled_ms.get() * 1e6) } else { 0.0 };
            (rate, s.sampled.get())
        });
        let calls = core.calls.get();
        let bytes = core.bytes.get();
        crate::bringup_trace!(
            "PREFILL-COPY entries={issued} calls={calls} bytes={bytes} avg_call={} dma_gbps={gbps:.1} sampled={n} issue_ms={:.1} stream_ms={stream_ms:.1} avg_gbps_over_stream={:.1} blocking: {}",
            bytes.checked_div(calls).unwrap_or(0),
            core.issue_time.get().as_secs_f64() * 1e3,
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
