//! Helper-thread side of HostStage: the shared job claim and copy loop, the finite FP16 block-scale check of copied
//! experts, the LELEKA_STAGE_VERIFY switch and the optional Windows page-cache priority for the layers read first.

#[cfg(windows)]
use super::LOW_PRIORITY;
use super::{Arc, Job, NON_FINITE, NORMAL_PRIORITY, Ordering, Shared, thread};
use leleka_model_format::qwen4exp::{TRELLIS_BLOCK_BYTES, TRELLIS_EXPERT_KIND};

/// Bring-up: `LELEKA_BRINGUP_TRACE` and `LELEKA_STAGE_VERIFY` compare every staged buffer with its source when its DMA
/// is released.
pub(super) fn verify_enabled() -> bool {
    crate::bringup_trace_enabled() && crate::settings::STAGE_VERIFY.get()
}

/// Memory priority for the page-cache pages of the experts a layer's helpers read (Windows only,
/// `LELEKA_STAGE_PRIORITY=on|off|<GiB>`).
///
/// Every chunk of a long prompt reads every expert the GPU does not hold, the first layer to the last, then starts
/// again at the first.
/// The file cache keeps the most recently used pages, so a scan longer than the cache finds none of its pages again:
/// with 10 GiB of cache and 40 GiB to read, every chunk reads all 40 GiB from the drive. Reading the first layers at a
/// low memory priority makes the memory manager repurpose their pages first, so the pages of the last layers stay
/// cached from one chunk to the next (measured with `wsrun-lvv/iobench.ps1`: a cyclic scan of 12 GiB through ~7 GiB of
/// cache took 3.0-3.7 s per pass without it and 0.8 s with it). The first `layers - n` layers read at low priority,
/// where `n` layers fit the budget: `LELEKA_STAGE_PRIORITY=<GiB>`, or with `on` 90 % of the available RAM less 2 GiB.
/// Only which pages the cache keeps changes, never a byte read or its order. Off unless asked for (until measured on
/// the laptop).
pub(in super::super) fn layer_priority((layer, layers): (usize, usize), per_layer_bytes: usize) -> u8 {
    #[cfg(windows)]
    {
        let Some(fixed) = crate::settings::STAGE_PRIORITY.get() else { return 0 };
        let budget = match fixed {
            Some(bytes) => bytes,
            None => match libc::physical_memory() {
                Some((_, available)) => (available.saturating_sub(2 << 30) as f64 * 0.9) as u64,
                None => return 0,
            },
        };
        let high = (budget / per_layer_bytes.max(1) as u64) as usize;
        if layer + high < layers { LOW_PRIORITY } else { NORMAL_PRIORITY }
    }
    #[cfg(not(windows))]
    {
        let _ = (layer, layers, per_layer_bytes);
        0
    }
}

/// Set the calling thread's memory priority (a no-op off Windows).
pub(super) fn apply_priority(priority: u8) {
    #[cfg(windows)]
    {
        let _ = libc::set_thread_memory_priority(u32::from(priority));
    }
    #[cfg(not(windows))]
    {
        let _ = priority;
    }
}

/// Block bytes of the routed formats with one FP16 scale per block (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS,
/// IQ4_NL, Q2_0, and IQ1_M whose scale is spread over its four 16-bit sub-scales); `None` for any other kind, which
/// is refused.
pub(super) fn block_bytes(kind: u32) -> Option<usize> {
    match kind {
        8 => Some(34),
        16 => Some(66),
        17 => Some(74),
        29 => Some(56),
        18 => Some(98),
        21 => Some(110),
        22 => Some(82),
        23 => Some(136),
        20 | 42 => Some(18),
        _ => None,
    }
}
/// The FP16 scale bits of one block: the leading half, or for IQ1_M the nibbles the four sub-scales (offset 48)
/// carry in their top four bits.
fn scale_bits(kind: u32, block: &[u8]) -> u16 {
    if kind != 29 {
        return u16::from_le_bytes([block[0], block[1]]);
    }
    let sub = |i: usize| u16::from_le_bytes([block[48 + 2 * i], block[49 + 2 * i]]);
    (sub(0) >> 12) | ((sub(1) >> 8) & 0x00f0) | ((sub(2) >> 4) & 0x0f00) | (sub(3) & 0xf000)
}
/// The kind a staged piece is checked as: a matrix in trellis rows keeps its scales at the end of every row, so its
/// check also needs the blocks a row, carried above the kind.
pub(in super::super) fn staged_check_kind(kind: u32, blocks_per_row: u32) -> u32 {
    if kind == TRELLIS_EXPERT_KIND { kind | (blocks_per_row << 16) } else { kind }
}
/// Every block's FP16 scale finite (exponent field not all ones), whole blocks (trellis rows: whole rows) only.
pub(in super::super) fn scales_finite(kind: u32, bytes: &[u8]) -> bool {
    if kind & 0xffff == TRELLIS_EXPERT_KIND {
        return trellis_scales_finite((kind >> 16) as usize, bytes);
    }
    let Some(block) = block_bytes(kind) else { return false };
    bytes.len().is_multiple_of(block) && bytes.chunks_exact(block).all(|b| scale_bits(kind, b) & 0x7c00 != 0x7c00)
}
fn trellis_scales_finite(blocks_per_row: usize, bytes: &[u8]) -> bool {
    let row = blocks_per_row * TRELLIS_BLOCK_BYTES;
    let finite = |scales: &[u8; 2]| u16::from_le_bytes(*scales) & 0x7c00 != 0x7c00;
    row != 0
        && bytes.len().is_multiple_of(row)
        && bytes.chunks_exact(row).all(|r| r[row - 2 * blocks_per_row..].as_chunks::<2>().0.iter().all(finite))
}

impl Shared {
    pub(super) fn claim(&self, generation: u32) -> Option<usize> {
        let mut current = self.head.load(Ordering::Acquire);
        loop {
            if (current >> 32) as u32 != generation {
                return None;
            }
            let n = ((current >> 16) & 0xffff) as usize;
            let j = (current & 0xffff) as usize;
            if j >= n {
                return None;
            }
            // SeqCst: this successful claim and `HostStage::finish`'s `head` store / `active` load form a
            // store-buffering (Dekker) pair with `work`'s `active` increment; weaker orderings let `finish` read
            // `active == 0` while a helper's claim still read the pre-`finish` `head`, i.e. a copy from a bank the
            // caller is about to release.
            match self.head.compare_exchange_weak(current, current + 1, Ordering::SeqCst, Ordering::Acquire) {
                Ok(_) => return Some(j),
                Err(actual) => current = actual,
            }
        }
    }
    /// `finish` (or a later generation) emptied the claim word: no job of generation `seen` may be copied any more.
    pub(super) fn finished(&self, seen: u32) -> bool {
        let head = self.head.load(Ordering::Acquire);
        (head >> 32) as u32 != seen || (head >> 16) & 0xffff == 0
    }
    pub(super) fn work(&self) {
        let mut seen = 0u32;
        let mut applied = NORMAL_PRIORITY;
        loop {
            let Some(jobs) = self.await_jobs(&mut seen) else { return };
            while self.work_one(&jobs, seen, &mut applied) {}
        }
    }
    /// Sleep until a new generation of jobs (or quit) is published; `None` means quit.
    fn await_jobs(&self, seen: &mut u32) -> Option<Arc<[Job]>> {
        let mut wake = self.wake.lock().unwrap_or_else(|p| p.into_inner());
        while !wake.quit && wake.generation == *seen {
            wake = self.cv.wait(wake).unwrap_or_else(|p| p.into_inner());
        }
        if wake.quit {
            return None;
        }
        *seen = wake.generation;
        Some(Arc::clone(&wake.jobs))
    }
    /// Claim and copy one job of generation `seen`; false once none is left.
    fn work_one(&self, jobs: &[Job], seen: u32, applied: &mut u8) -> bool {
        self.active.fetch_add(1, Ordering::SeqCst); // before the claim; pairs with `finish` (see `claim`)
        let Some(j) = self.claim(seen) else {
            self.active.fetch_sub(1, Ordering::AcqRel);
            return false;
        };
        if !self.cancelled(j, seen) {
            self.copy_job(jobs[j], j, seen, applied);
        }
        self.active.fetch_sub(1, Ordering::AcqRel);
        true
    }
    /// Whether the layer was finished while job `j` waited for its ring buffer.
    fn cancelled(&self, j: usize, seen: u32) -> bool {
        let ring = self.buffers.len();
        // buffer j % ring holds job j - ring until that job's DMA completed
        let mut cancelled = false;
        while j >= ring && self.released.load(Ordering::Acquire) <= j - ring {
            if self.finished(seen) {
                cancelled = true;
                break;
            }
            thread::yield_now();
        }
        // `finish` empties `head` BEFORE it raises `released` to "everything free": a helper that read only the
        // raised `released` leaves the loop above without having looked at `head`, and would copy into a ring
        // buffer whose previous DMA may still be reading it. Look once more, now that `released` was seen.
        cancelled | self.finished(seen)
    }
    fn copy_job(&self, job: Job, j: usize, seen: u32, applied: &mut u8) {
        let wanted = if job.priority == 0 { NORMAL_PRIORITY } else { job.priority };
        if wanted != *applied {
            apply_priority(wanted);
            *applied = wanted;
        }
        let base = self.buffers[j % self.buffers.len()];
        let finite = self.copy_pieces(job, base);
        self.ready[j].store(if finite { seen } else { seen | NON_FINITE }, Ordering::Release);
    }
    /// Copy the job's pieces into its ring buffer; false when a piece overflows the buffer or has a non-finite scale.
    fn copy_pieces(&self, job: Job, base: usize) -> bool {
        let mut offset = 0usize;
        let mut finite = true;
        for (address, length, kind) in job.pieces {
            if offset + length > self.buffer_bytes {
                finite = false;
                break;
            }
            // SAFETY: `address..+length` lies in a bank the copy ring retains until `finish` has seen
            // this helper leave (active == 0); the destination is this job's exclusive buffer (its
            // previous job's DMA completed: `released`), inside the owned allocation.
            let (source, destination) = unsafe {
                (
                    std::slice::from_raw_parts(address as *const u8, length),
                    std::slice::from_raw_parts_mut((base + offset) as *mut u8, length),
                )
            };
            destination.copy_from_slice(source);
            finite &= scales_finite(kind, destination);
            offset += length;
        }
        finite
    }
}
