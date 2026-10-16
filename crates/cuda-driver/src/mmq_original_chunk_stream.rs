//! prefill.cpp's `stream_all` (1159-1286) order for a page-locked (registered) expert bank: every expert of every
//! layer of the chunk that the arena cache does not hold is copied, layer by layer in id order, into the copy ring
//! (entry k lands in slot k % ring), whether or not the routing uses it.
//!
//! The port's compute path drains with context-wide synchronizations (cuCtxSynchronize) after every stage, and
//! such a drain also waits for every copy queued on the copy stream: copies queued ahead of a mixer would be waited
//! for at its first drain. (A free-running issuer thread, the Original's D-5, made every mixer drain wait for the
//! issuer to fill the ring: measured slower, job 707.) So the copies are enqueued on the calling thread, at two
//! kinds of points:
//!   * the layer's MoE: entries up to the ring's capacity, within the current layer only (as the per-layer ring);
//!   * `prefetch_point` (called by a long mixer producer right after its last drain before a sync-free batch of
//!     kernels, the GDN prompt producer): as many entries of the next MoE layer as its measured batch time covers,
//!     so those copies run under the mixer's kernels and are complete by its closing drain.
//! The consumer (the per-layer copy ring) waits for entry k's `copied` event on the compute stream before
//! gathering it and records `used` after; entries a layer does not route are released in order. Same bytes into
//! the same kind of slot, gathered by the same kernels: the layer's products do not change.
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
    /// measured length of the last prefetch window (point to closing drain) and the bytes/s estimate
    window: Cell<Duration>,
    window_start: Cell<Option<Instant>>,
    bytes_per_second: f64,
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
        let limit = limit.min(self.entries.len()).min(self.consumed.get() + self.ring());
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
    fn issue(&self, k: usize) -> Result<()> {
        let entry = self.entries[k];
        let slot = k % self.ring();
        if k >= self.ring() {
            // the slot's previous entry was gathered (or released) on the compute stream
            self.api.wait(self.copy, self.used[slot])?;
        }
        let (target, capacity) = self.targets[slot];
        let mut offset = 0usize;
        for (address, length) in entry.pieces {
            let end = offset.checked_add(length).ok_or(Error::InvalidSize)?;
            if end > capacity {
                return Err(Error::InvalidSize);
            }
            self.api.copy_raw(target.checked_subspan(capacity, offset, length)?, address, length, self.copy)?;
            offset = end;
        }
        self.api.record(self.copied[slot], self.copy)
    }
}

thread_local! {
    /// The active chunk stream of this thread, for `prefetch_point` (the producers have no schedule handle).
    static ACTIVE: RefCell<Option<Rc<Core>>> = const { RefCell::new(None) };
}

/// Called by a long mixer producer right after its last drain and before its sync-free kernel batch: enqueue as
/// many next-MoE entries as the previous window covered. The caller must call `prefetch_window_end` after its
/// closing drain. No-op without an active stream. The caller's Context must be current.
pub(crate) fn prefetch_point() {
    ACTIVE.with(|active| {
        let Some(core) = active.borrow().clone() else { return };
        core.window_start.set(Some(Instant::now()));
        let window = core.window.get();
        if window.is_zero() {
            return;
        }
        let layer = core.next_layer.get();
        if layer >= 48 {
            return;
        }
        let blob: usize = core
            .entries
            .get(core.issued.get())
            .map_or(0, |e| e.pieces.iter().map(|p| p.1).sum());
        if blob == 0 {
            return;
        }
        // 90% of the window: the copies must be done by the window's closing drain
        let budget = (window.as_secs_f64() * 0.9 * core.bytes_per_second / blob as f64) as usize;
        let limit = (core.issued.get() + budget).min(core.layer_end(layer));
        let _ = core.issue_until(limit);
    });
}
/// The producer's closing drain returned: record the window length for the next `prefetch_point`.
pub(crate) fn prefetch_window_end() {
    ACTIVE.with(|active| {
        if let Some(core) = active.borrow().as_ref()
            && let Some(start) = core.window_start.take()
        {
            core.window.set(start.elapsed());
        }
    });
}

/// One chunk's stream and the consumer's cursor (the caller's thread only).
pub(super) struct ChunkStream {
    core: Rc<Core>,
}
impl ChunkStream {
    /// `entries` in stream order (layers ascending, experts ascending within a layer, from `first` to 48);
    /// `targets` the ring slots; `copied`/`used` one raw event per slot (created by the caller on this Context).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start(
        api: Api,
        copy: usize,
        first: u8,
        entries: Vec<Entry>,
        targets: Vec<(BufferHandle, usize)>,
        copied: Vec<usize>,
        used: Vec<usize>,
        bytes_per_second: f64,
    ) -> Result<Self> {
        if targets.is_empty() || copied.len() != targets.len() || used.len() != targets.len() || first >= 48 {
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
            window: Cell::new(Duration::ZERO),
            window_start: Cell::new(None),
            bytes_per_second: bytes_per_second.max(1e9),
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
    pub(super) fn api(&self) -> &Api {
        &self.core.api
    }
}
impl Drop for ChunkStream {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
