//! ChunkStream state for the prompt-chunk expert stream: an ordered list of expert copy entries (layer, expert)
//! feeding the ring slots, the shared Core and timing Stats, the issuer-thread setup and issue depth; Drop stops it.

use super::{
    ACTIVE, Api, Arc, AtomicBool, AtomicU64, AtomicUsize, BufferHandle, ChunkStream, Core, Entry, Error, LAYER_BOUNDS,
    MAX_EXPERTS, MAX_LAYERS, Ordering, Result, Stats,
};

/// The device buffer an entry copies into and the byte count it holds.
type CopyTarget = (BufferHandle, usize);

fn env_number(name: &str) -> Option<usize> {
    crate::settings::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok())
}

/// Everything `Core::new` takes besides the layer bounds, the first layer and the issue depth.
pub(crate) struct CoreParts {
    pub(crate) api: Api,
    pub(crate) entries: Vec<Entry>,
    pub(crate) targets: Vec<(BufferHandle, usize)>,
    pub(crate) copied: Vec<usize>,
    pub(crate) used: Vec<usize>,
    pub(crate) starts: Vec<usize>,
    pub(crate) copy: usize,
    pub(crate) topup: usize,
    pub(crate) context: usize,
}

impl Stats {
    /// Timing events exist only with LELEKA_PREFILL_COPY_STATS.
    fn new(starts: Vec<usize>) -> Option<Self> {
        (!starts.is_empty()).then(|| Self {
            starts,
            sampled_ns: AtomicU64::new(0),
            sampled_bytes: AtomicU64::new(0),
            sampled: AtomicU64::new(0),
        })
    }
}

impl Core {
    fn new(parts: CoreParts, layer_start: [usize; LAYER_BOUNDS], (first, depth): (u8, usize)) -> Self {
        let CoreParts { api, entries, targets, copied, used, starts, copy, topup, context } = parts;
        Self {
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
            stats: Stats::new(starts),
            jitter: AtomicU64::new(env_number("LELEKA_PREFILL_STREAM_JITTER").unwrap_or(0) as u64),
        }
    }
}

impl ChunkStream {
    /// `entries` in stream order (layers ascending, experts ascending within a layer, from `first` to 48);
    /// `targets` the ring slots; `copied`/`used` one raw event per slot (created by the caller on this Context);
    /// `starts` the per-slot timing events of LELEKA_PREFILL_COPY_STATS (empty without it); `context` the raw
    /// context token for the issuer thread.
    pub(in super::super) fn start(first: u8, parts: CoreParts) -> Result<Self> {
        Self::check_shapes(first, (&parts.targets, &parts.copied, &parts.used, &parts.starts))?;
        Self::check_entries(first, &parts.entries)?;
        let layer_start = Self::layer_starts(&parts.entries);
        let depth = Self::issue_depth(parts.targets.len());
        let core = Arc::new(Core::new(parts, layer_start, (first, depth)));
        let thread = Self::spawn_issuer(&core, depth)?;
        Ok(Self { core, thread })
    }
    fn check_shapes(
        first: u8,
        (targets, copied, used, starts): (&[CopyTarget], &[usize], &[usize], &[usize]),
    ) -> Result<()> {
        if targets.is_empty()
            || copied.len() != targets.len()
            || used.len() != targets.len()
            || usize::from(first) >= MAX_LAYERS as usize
            || !(starts.is_empty() || starts.len() == targets.len())
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    fn check_entries(first: u8, entries: &[Entry]) -> Result<()> {
        let outside =
            |e: &Entry| e.layer < first || usize::from(e.layer) >= MAX_LAYERS as usize || e.expert >= MAX_EXPERTS;
        let unordered = entries.windows(2).any(|w| (w[0].layer, w[0].expert) >= (w[1].layer, w[1].expert));
        if unordered || entries.iter().any(outside) {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    /// The first entry of every layer (one bound past the last of the largest model).
    fn layer_starts(entries: &[Entry]) -> [usize; LAYER_BOUNDS] {
        let mut layer_start = [0usize; LAYER_BOUNDS];
        let mut k = 0usize;
        for (layer, start) in layer_start.iter_mut().enumerate() {
            while k < entries.len() && usize::from(entries[k].layer) < layer {
                k += 1;
            }
            *start = k;
        }
        layer_start
    }
    /// Entries outstanding on the copy stream: 0 selects the inline mode.
    fn issue_depth(targets: usize) -> usize {
        let threaded = crate::settings::var("LELEKA_PREFILL_ISSUER").map_or(true, |v| v != "inline");
        if threaded && targets > 1 {
            (match crate::compute_drain::issue_depth_override() {
                0 => env_number("LELEKA_PREFILL_DEPTH").unwrap_or(2),
                n => n,
            })
            .clamp(1, targets - 1)
        } else {
            0
        }
    }
    /// The issuer thread, or (inline mode) the thread-local active stream.
    fn spawn_issuer(core: &Arc<Core>, depth: usize) -> Result<Option<std::thread::JoinHandle<()>>> {
        if depth > 0 {
            let shared = Arc::clone(core);
            Ok(Some(
                std::thread::Builder::new()
                    .name("leleka-expert-issuer".into())
                    .spawn(move || shared.issuer())
                    .map_err(|_| Error::HostAllocation)?,
            ))
        } else {
            ACTIVE.with(|active| *active.borrow_mut() = Some(Arc::clone(core)));
            Ok(None)
        }
    }
    pub(in super::super) fn next_layer_is(&self, layer: u8) -> bool {
        self.core.next_layer.load(Ordering::Relaxed) == usize::from(layer)
    }
    /// Whether entry `k` copies exactly these gate/up/down byte ranges.
    pub(in super::super) fn entry_matches(&self, k: usize, parts: [&[u8]; 3]) -> bool {
        self.core
            .entries
            .get(k)
            .is_some_and(|e| e.exact.iter().zip(parts).all(|(&(a, n), p)| a == p.as_ptr() as usize && n == p.len()))
    }
    /// Slot offsets of entry `k`'s exact gate/up/down pieces.
    pub(in super::super) fn entry_at(&self, k: usize) -> Result<[usize; 3]> {
        self.core.entries.get(k).map(|e| e.at).ok_or(Error::InvalidProjectionShape)
    }
    /// Entry index of `expert` in `layer`, if the stream carries it (not arena-resident).
    pub(in super::super) fn entry(&self, layer: u8, expert: u32) -> Option<usize> {
        let (a, b) = (self.core.layer_start[usize::from(layer)], self.core.layer_start[usize::from(layer) + 1]);
        self.core.entries[a..b].binary_search_by_key(&expert, |e| e.expert).ok().map(|i| a + i)
    }
    /// Release (record `used`, consume) every entry before `upto` in order on `compute`.
    pub(super) fn release_until(&mut self, upto: usize, compute: usize) -> Result<()> {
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
    pub(in super::super) fn stage_ahead(&mut self, k: usize) -> Result<()> {
        let layer = self.core.entries.get(k).ok_or(Error::InvalidProjectionShape)?.layer;
        let end = self.core.layer_end(layer);
        self.core.want(end)
    }
    /// Make entry `k` ready on `compute`: its slot and the slot's byte capacity.
    pub(in super::super) fn acquire(&mut self, k: usize, compute: usize) -> Result<(BufferHandle, usize)> {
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
    pub(in super::super) fn consumed(&mut self, k: usize, compute: usize) -> Result<()> {
        if self.core.consumed.load(Ordering::Relaxed) != k || self.core.issued.load(Ordering::Acquire) <= k {
            return Err(Error::InvalidProjectionShape);
        }
        let slot = k % self.core.ring();
        self.core.api.record(self.core.used[slot], compute)?;
        self.core.consumed.store(k + 1, Ordering::Release);
        Ok(())
    }
    /// The layer's last routed expert was gathered: release its remaining entries and move to the next layer.
    pub(in super::super) fn finish_layer(&mut self, layer: u8, compute: usize) -> Result<()> {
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
    pub(in super::super) fn stop(&mut self) -> Result<()> {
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
    pub(in super::super) fn report(&self, stream_ms: f64) {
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
            "PREFILL-COPY mode={} entries={issued} calls={calls} bytes={bytes} avg_call={} dma_gbps={gbps:.1} \
             sampled={n} issue_ms={:.1} stream_ms={stream_ms:.1} avg_gbps_over_stream={:.1} blocking: {}",
            if core.depth > 0 { "thread" } else { "inline" },
            bytes.checked_div(calls).unwrap_or(0),
            core.issue_ns.load(Ordering::Relaxed) as f64 / 1e6,
            if stream_ms > 0.0 { bytes as f64 / (stream_ms * 1e6) } else { 0.0 },
            crate::compute_drain::take_blocking_report()
        );
    }
}
impl Drop for ChunkStream {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
