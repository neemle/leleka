//! prefill.cpp's `stream_all` with its own issuer thread (1159-1286, D-5), for a page-locked (registered) expert
//! bank: every expert of every layer of the chunk that the arena cache does not hold is copied, layer by layer in
//! id order, into the copy ring (entry k lands in slot k % ring), whether or not the routing uses it. The copies
//! therefore run while the mixers and the router of the next layers compute, not only during that layer's MoE.
//!
//! The issuer thread only enqueues: it waits for entry k - ring to be consumed (its `used` event is on the compute
//! stream) before reusing that slot, and keeps at most `inflight` copies queued, so a context-wide synchronization
//! of the compute path waits for a few copies at most. The consumer (the per-layer copy ring) waits for entry k's
//! `copied` event on the compute stream before gathering it and records `used` after; entries a layer does not
//! route are released in order. Same bytes into the same kind of slot, gathered by the same kernels: the
//! layer's products do not change.
#![allow(unsafe_code)]
use crate::ffi::BufferHandle;
use crate::ffi::original_stager::Api;
use crate::{Error, Result, combine};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub(super) layer: u8,
    pub(super) expert: u32,
    /// gate/up/down host ranges (page-locked bank), copied back to back into the slot
    pub(super) pieces: [(usize, usize); 3],
}
struct Shared {
    entries: Vec<Entry>,
    targets: Vec<(BufferHandle, usize)>,
    copied: Vec<usize>,
    used: Vec<usize>,
    issued: AtomicUsize,
    consumed: AtomicUsize,
    stop: AtomicBool,
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
    inflight: usize,
    copy: usize,
}
impl Shared {
    fn fail(&self, error: Error) {
        self.failed.store(true, Ordering::Release);
        self.stop.store(true, Ordering::Release);
        if let Ok(mut first) = self.error.lock() {
            first.get_or_insert(error);
        }
    }
    fn ring(&self) -> usize {
        self.targets.len()
    }
    fn issue(&self, api: &Api, k: usize) -> Result<()> {
        let entry = self.entries[k];
        let slot = k % self.ring();
        if k >= self.ring() {
            // the slot's previous entry was gathered (or released) on the compute stream
            api.wait(self.copy, self.used[slot])?;
        }
        let (target, capacity) = self.targets[slot];
        let mut offset = 0usize;
        for (address, length) in entry.pieces {
            let end = offset.checked_add(length).ok_or(Error::InvalidSize)?;
            if end > capacity {
                return Err(Error::InvalidSize);
            }
            api.copy_raw(target.checked_subspan(capacity, offset, length)?, address, length, self.copy)?;
            offset = end;
        }
        api.record(self.copied[slot], self.copy)
    }
}
fn issuer(api: Arc<Api>, shared: Arc<Shared>, context: usize) {
    if let Err(e) = api.worker_enter(context) {
        shared.fail(e);
        return;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        for k in 0..shared.entries.len() {
            let ring = shared.ring();
            // the slot is free once entry k - ring was consumed
            while k >= shared.consumed.load(Ordering::Acquire).saturating_add(ring) {
                if shared.stop.load(Ordering::Acquire) {
                    return Ok(());
                }
                thread::yield_now();
            }
            // at most `inflight` copies queued: wait for entry k - inflight's copy
            if k >= shared.inflight {
                let event = shared.copied[(k - shared.inflight) % ring];
                while !api.event_query(event)? {
                    if shared.stop.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    thread::yield_now();
                }
            }
            if shared.stop.load(Ordering::Acquire) {
                return Ok(());
            }
            shared.issue(&api, k)?;
            shared.issued.store(k + 1, Ordering::Release);
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => shared.fail(e),
        Err(_) => shared.fail(Error::InvalidDriverValue("prefill expert issuer panic")),
    }
    if let Err(e) = api.worker_leave(context) {
        shared.fail(e);
    }
}

/// One chunk's stream: the issuer thread and the consumer's cursor.
pub(super) struct ChunkStream {
    api: Arc<Api>,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    /// first entry of every layer (49 bounds)
    layer_start: [usize; 49],
    pub(super) next_layer: u8,
    cursor: usize,
}
impl ChunkStream {
    /// `entries` in stream order (layers ascending, experts ascending within a layer, from `first` to 48);
    /// `targets` the ring slots; `copied`/`used` one raw event per slot (created by the caller on this Context).
    pub(super) fn start(
        api: Arc<Api>,
        context: usize,
        copy: usize,
        first: u8,
        entries: Vec<Entry>,
        targets: Vec<(BufferHandle, usize)>,
        copied: Vec<usize>,
        used: Vec<usize>,
        inflight: usize,
    ) -> Result<Self> {
        if targets.is_empty() || copied.len() != targets.len() || used.len() != targets.len() || first >= 48 {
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
        if entries.windows(2).any(|w| (w[0].layer, w[0].expert) >= (w[1].layer, w[1].expert))
            || entries.iter().any(|e| e.layer < first || e.layer >= 48 || e.expert >= 512)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let shared = Arc::new(Shared {
            entries,
            targets,
            copied,
            used,
            issued: AtomicUsize::new(0),
            consumed: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            inflight: inflight.max(1),
            copy,
        });
        let thread = {
            let (api, shared) = (Arc::clone(&api), Arc::clone(&shared));
            thread::Builder::new()
                .name("leleka-prefill-issuer".into())
                .stack_size(256 * 1024)
                .spawn(move || issuer(api, shared, context))
                .map_err(|_| Error::HostAllocation)?
        };
        Ok(Self { api, shared, thread: Some(thread), layer_start, next_layer: first, cursor: layer_start[usize::from(first)] })
    }
    pub(super) fn next_layer_is(&self, layer: u8) -> bool {
        self.next_layer == layer
    }
    /// Whether entry `k` copies exactly these gate/up/down byte ranges.
    pub(super) fn entry_matches(&self, k: usize, parts: [&[u8]; 3]) -> bool {
        self.shared.entries.get(k).is_some_and(|e| {
            e.pieces.iter().zip(parts).all(|(&(a, n), p)| a == p.as_ptr() as usize && n == p.len())
        })
    }
    pub(super) fn healthy(&self) -> Result<()> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(self.shared.error.lock().ok().and_then(|mut e| e.take()).unwrap_or(Error::ContextPoisoned));
        }
        Ok(())
    }
    /// Entry index of `expert` in `layer`, if the stream carries it (not arena-resident).
    pub(super) fn entry(&self, layer: u8, expert: u32) -> Option<usize> {
        let (a, b) = (self.layer_start[usize::from(layer)], self.layer_start[usize::from(layer) + 1]);
        self.shared.entries[a..b].binary_search_by_key(&expert, |e| e.expert).ok().map(|i| a + i)
    }
    /// Release (record `used`, consume) every entry before `upto` in order on `compute`.
    pub(super) fn release_until(&mut self, upto: usize, compute: usize) -> Result<()> {
        while self.cursor < upto {
            self.healthy()?;
            // an unconsumed entry may not even be issued yet: its copy must be queued before the release
            // is ordered after it, or a later re-use of the slot could overtake the copy
            while self.shared.issued.load(Ordering::Acquire) <= self.cursor {
                self.healthy()?;
                thread::yield_now();
            }
            let slot = self.cursor % self.shared.ring();
            self.api.wait(compute, self.shared.copied[slot])?;
            self.api.record(self.shared.used[slot], compute)?;
            self.cursor += 1;
            self.shared.consumed.store(self.cursor, Ordering::Release);
        }
        Ok(())
    }
    /// Make entry `k` (the cursor) ready on `compute`: its slot and the slot's byte capacity.
    pub(super) fn acquire(&mut self, k: usize, compute: usize) -> Result<(BufferHandle, usize)> {
        self.release_until(k, compute)?;
        if self.cursor != k {
            return Err(Error::InvalidProjectionShape);
        }
        while self.shared.issued.load(Ordering::Acquire) <= k {
            self.healthy()?;
            thread::yield_now();
        }
        let slot = k % self.shared.ring();
        self.api.wait(compute, self.shared.copied[slot])?;
        Ok(self.shared.targets[slot])
    }
    /// The gather of entry `k` (the cursor) is enqueued on `compute`: mark its slot used.
    pub(super) fn consumed(&mut self, k: usize, compute: usize) -> Result<()> {
        if self.cursor != k {
            return Err(Error::InvalidProjectionShape);
        }
        let slot = k % self.shared.ring();
        self.api.record(self.shared.used[slot], compute)?;
        self.cursor += 1;
        self.shared.consumed.store(self.cursor, Ordering::Release);
        Ok(())
    }
    /// The layer's last routed expert was gathered: release its remaining entries and move to the next layer.
    pub(super) fn finish_layer(&mut self, layer: u8, compute: usize) -> Result<()> {
        if layer != self.next_layer {
            return Err(Error::InvalidProjectionShape);
        }
        let end = self.layer_start[usize::from(layer) + 1];
        self.release_until(end, compute)?;
        self.next_layer += 1;
        Ok(())
    }
    pub(super) fn complete(&self) -> bool {
        self.cursor == self.shared.entries.len()
    }
    /// Stop and join the issuer. The caller drains the copy stream afterwards before the slots or the bank go.
    pub(super) fn stop(&mut self) -> Result<()> {
        self.shared.stop.store(true, Ordering::Release);
        let mut result = Ok(());
        if let Some(t) = self.thread.take()
            && t.join().is_err()
        {
            result = Err(Error::InvalidDriverValue("prefill expert issuer join"));
        }
        if self.shared.failed.load(Ordering::Acquire) {
            result = combine(result, Err(self.shared.error.lock().ok().and_then(|mut e| e.take()).unwrap_or(Error::ContextPoisoned)));
        }
        result
    }
    /// The raw per-slot events, for the owner to destroy after the drain.
    pub(super) fn events(&self) -> (Vec<usize>, Vec<usize>) {
        (self.shared.copied.clone(), self.shared.used.clone())
    }
}
impl Drop for ChunkStream {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
