//! `Core` of the chunk stream: the ring window, which chunks are needed and wanted, issuing and harvesting their
//! copies, with jitter and piece splitting.
//! Apart from the chunk stream's types in `chunk_stream`.

use super::{ACTIVE, Core, Duration, Entry, Error, Instant, Ordering, Result};

impl Core {
    pub(super) fn ring(&self) -> usize {
        self.targets.len()
    }
    pub(super) fn layer_end(&self, layer: u8) -> usize {
        self.layer_start[usize::from(layer) + 1]
    }
    pub(super) fn limit(&self, wanted: usize) -> usize {
        wanted.min(self.entries.len()).min(self.consumed.load(Ordering::Acquire) + self.ring().min(self.ahead))
    }
    /// Inline mode: enqueue entries until `wanted` (never past the ring: entry k - ring must be consumed first).
    pub(super) fn issue_until(&self, wanted: usize) -> Result<()> {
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
    pub(super) fn need(&self, k: usize) -> Result<()> {
        if self.depth == 0 {
            return self.issue_until(k + 1);
        }
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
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
    pub(super) fn want(&self, wanted: usize) -> Result<()> {
        if self.depth == 0 { self.issue_until(wanted) } else { Ok(()) }
    }
    pub(super) fn entry_bytes(&self, k: usize) -> u64 {
        self.entries[k].pieces.iter().map(|p| p.1 as u64).sum()
    }
    /// Fold entry `k`'s DMA time into the sample when its events completed.
    pub(super) fn harvest(&self, k: usize, wait: bool) {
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
    pub(super) fn issue(&self, k: usize) -> Result<()> {
        self.apply_jitter();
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
        let copied_bytes = self.copy_pieces(&entry, slot)?;
        self.bytes.fetch_add(copied_bytes as u64, Ordering::Relaxed);
        let recorded = self.api.record(self.copied[slot], self.copy);
        self.issue_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        recorded
    }
    /// LELEKA_PREFILL_STREAM_JITTER (race hunt): pseudo-random host delays between the copies' enqueues.
    fn apply_jitter(&self) {
        let jitter = self.jitter.load(Ordering::Relaxed);
        if jitter != 0 {
            let mut x = jitter;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.jitter.store(x, Ordering::Relaxed);
            if x.is_multiple_of(5) {
                std::thread::sleep(Duration::from_micros(x >> 8 & 0x3ff));
            }
        }
    }
    /// Enqueue the entry's pieces into its ring slot; returns the bytes copied.
    fn copy_pieces(&self, entry: &Entry, slot: usize) -> Result<usize> {
        let (target, capacity) = self.targets[slot];
        let mut copied_bytes = 0usize;
        for (piece, &(address, length)) in entry.pieces.iter().enumerate() {
            let end = entry.dest[piece].checked_add(length).ok_or(Error::InvalidSize)?;
            if end > capacity {
                return Err(Error::InvalidSize);
            }
            self.api.copy_raw(
                target.checked_subspan(capacity, entry.dest[piece], length)?,
                address,
                length,
                self.copy,
            )?;
            self.calls.fetch_add(1, Ordering::Relaxed);
            copied_bytes += length;
        }
        Ok(copied_bytes)
    }
    /// The issuer thread: keep `depth` entries outstanding, never past the ring.
    pub(super) fn issuer(&self) {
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
            if !self.can_issue(k) {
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
    /// Entry `k` is within the allowed lead and the copy `depth` entries earlier completed.
    fn can_issue(&self, k: usize) -> bool {
        k < self.limit(k + 1)
            && (k < self.depth || self.api.event_query(self.copied[(k - self.depth) % self.ring()]).unwrap_or(false))
    }
}

/// Called by `Api::synchronize` while a chunk stream is active, right before a compute drain waits: inline mode
/// queues the next `topup` entries (never past the ring). The caller's Context is current. No-op otherwise.
pub(crate) fn prefetch_point() {
    ACTIVE.with(|active| {
        let Some(core) = active.borrow().clone() else { return };
        let _ = core.issue_until(core.issued.load(Ordering::Relaxed) + core.topup);
    });
}
