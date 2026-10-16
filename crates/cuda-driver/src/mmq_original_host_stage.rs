//! prefill.cpp `Stager` (166..294): the prompt path's host staging of experts that are not page-locked. Helper
//! threads copy each such expert's gate/up/down bytes, in launch order, into a ring of page-locked host buffers
//! ahead of the launches; the launching thread DMAs a buffer once its copy is ready, and the buffer is free again
//! once that DMA has completed. Copied in line by the launching thread (a pageable `cuMemcpyHtoDAsync`, which the
//! driver stages and which faults a mapped file in on one thread), the GPU waited for every copy.
//!
//! The helpers also check every block scale of the bytes they copied finite (the routed formats' one FP16 field,
//! see `encoded_finite` of the runtime): a staged expert is admitted there instead of by a separate host pass
//! over the source, so the source is read once.
//!
//! The helpers never call CUDA: the launching thread records the DMA events and releases the buffers. Every job
//! pointer is into a bank the copy ring retains, and `finish` (run before the ring releases the bank, on every
//! path) returns only once no helper is copying.
// Raw page-locked buffers shared with the helper threads (see the SAFETY notes).
#![allow(unsafe_code)]
use crate::{Error, Result, api};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Jobs of one layer at most (every routed expert).
const MAX_JOBS: usize = 512;

/// One expert's three role slices (address, length, raw GGUF kind), copied back to back into one buffer.
#[derive(Clone, Copy)]
pub(super) struct Job {
    pub(super) pieces: [(usize, usize, u32); 3],
}

struct Wake {
    generation: u32,
    jobs: Arc<[Job]>,
    quit: bool,
}
struct Shared {
    wake: Mutex<Wake>,
    cv: Condvar,
    /// generation << 32 | job count << 16 | next job to claim
    head: AtomicU64,
    /// the generation in which job j's buffer was filled (finite) / found non-finite (high bit)
    ready: Box<[AtomicU32]>,
    /// jobs below this have their buffers free again (their DMA completed)
    released: AtomicUsize,
    active: AtomicUsize,
    buffers: Box<[usize]>,
    buffer_bytes: usize,
}
const NON_FINITE: u32 = 1 << 31;

/// Block bytes of the routed formats with one leading FP16 scale per block (IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS,
/// IQ4_NL, Q2_0); `None` for any other kind, which is refused.
fn block_bytes(kind: u32) -> Option<usize> {
    match kind {
        18 => Some(98),
        21 => Some(110),
        22 => Some(82),
        23 => Some(136),
        20 | 42 => Some(18),
        _ => None,
    }
}
/// Every block's FP16 scale finite (exponent field not all ones), whole blocks only.
pub(super) fn scales_finite(kind: u32, bytes: &[u8]) -> bool {
    let Some(block) = block_bytes(kind) else { return false };
    bytes.len().is_multiple_of(block)
        && bytes.chunks_exact(block).all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00)
}

impl Shared {
    fn claim(&self, generation: u32) -> Option<usize> {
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
            match self.head.compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(j),
                Err(actual) => current = actual,
            }
        }
    }
    fn work(&self) {
        let mut seen = 0u32;
        loop {
            let jobs = {
                let mut wake = self.wake.lock().unwrap_or_else(|p| p.into_inner());
                while !wake.quit && wake.generation == seen {
                    wake = self.cv.wait(wake).unwrap_or_else(|p| p.into_inner());
                }
                if wake.quit {
                    return;
                }
                seen = wake.generation;
                Arc::clone(&wake.jobs)
            };
            loop {
                self.active.fetch_add(1, Ordering::AcqRel);
                let Some(j) = self.claim(seen) else {
                    self.active.fetch_sub(1, Ordering::AcqRel);
                    break;
                };
                let ring = self.buffers.len();
                // buffer j % ring holds job j - ring until that job's DMA completed
                let mut cancelled = false;
                while j >= ring && self.released.load(Ordering::Acquire) <= j - ring {
                    if (self.head.load(Ordering::Acquire) >> 32) as u32 != seen
                        || ((self.head.load(Ordering::Acquire) >> 16) & 0xffff) == 0
                    {
                        cancelled = true;
                        break;
                    }
                    thread::yield_now();
                }
                if !cancelled {
                    let job = jobs[j];
                    let base = self.buffers[j % ring];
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
                    self.ready[j].store(if finite { seen } else { seen | NON_FINITE }, Ordering::Release);
                }
                self.active.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

/// The page-locked ring and its helper threads, persistent across layers and chunks (one per copy schedule).
pub(super) struct HostStage {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    /// page-aligned allocations backing `shared.buffers`, page-locked while `registered`
    allocations: Vec<(*mut u8, std::alloc::Layout)>,
    registered: Vec<usize>,
    api: Option<api::MappedApi>,
    generation: u32,
    jobs: usize,
    issued: usize,
    poisoned: bool,
}
impl HostStage {
    /// `ring` page-locked buffers of `buffer_bytes`, `threads` helpers (prefill.cpp: 4 threads and 16 buffers,
    /// 32 and 128 when the experts are read in place from the model files; `STRATA_STAGER_THREADS` /
    /// `STRATA_STAGER_RING` override). The caller's Context must be current (page-locking).
    pub(super) fn new(buffer_bytes: usize, files: bool) -> Result<Self> {
        let atoi = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<i64>().ok());
        let hw = thread::available_parallelism().map_or(1, usize::from);
        let threads = match atoi("STRATA_STAGER_THREADS") {
            Some(t) => t.clamp(1, 32) as usize,
            None if files => 32,
            None => (hw / 4).clamp(2, 4),
        };
        let ring = match atoi("STRATA_STAGER_RING") {
            Some(r) => r.clamp(2, 256) as usize,
            None if files => 4 * threads,
            None => 16,
        };
        if buffer_bytes == 0 {
            return Err(Error::InvalidSize);
        }
        let page = api::page_size()?;
        let bytes = buffer_bytes.next_multiple_of(page);
        let layout = std::alloc::Layout::from_size_align(bytes, page).map_err(|_| Error::InvalidSize)?;
        let mut owner = Self {
            shared: Arc::new(Shared {
                wake: Mutex::new(Wake { generation: 0, jobs: Arc::from(Vec::new()), quit: false }),
                cv: Condvar::new(),
                head: AtomicU64::new(0),
                ready: (0..MAX_JOBS).map(|_| AtomicU32::new(0)).collect(),
                released: AtomicUsize::new(0),
                active: AtomicUsize::new(0),
                buffers: Box::new([]),
                buffer_bytes,
            }),
            threads: Vec::new(),
            allocations: Vec::new(),
            registered: Vec::new(),
            api: None,
            generation: 0,
            jobs: 0,
            issued: 0,
            poisoned: false,
        };
        owner.api = Some(api::MappedApi::load()?);
        let mut buffers = Vec::with_capacity(ring);
        for _ in 0..ring {
            // SAFETY: non-zero size, valid power-of-two alignment.
            let pointer = unsafe { std::alloc::alloc(layout) };
            if pointer.is_null() {
                return Err(Error::HostAllocation);
            }
            owner.allocations.push((pointer, layout));
            buffers.push(pointer as usize);
        }
        for &(pointer, layout) in &owner.allocations {
            owner.api.as_ref().ok_or(Error::ContextPoisoned)?.register_staging(pointer as usize, layout.size())?;
            owner.registered.push(pointer as usize);
        }
        Arc::get_mut(&mut owner.shared).ok_or(Error::ContextPoisoned)?.buffers = buffers.into_boxed_slice();
        for _ in 0..threads {
            let shared = Arc::clone(&owner.shared);
            let handle = thread::Builder::new()
                .name("leleka-stager".into())
                .stack_size(256 * 1024)
                .spawn(move || shared.work())
                .map_err(|_| Error::HostAllocation)?;
            owner.threads.push(handle);
        }
        Ok(owner)
    }
    pub(super) fn ring(&self) -> usize {
        self.shared.buffers.len()
    }
    pub(super) fn buffer_bytes(&self) -> usize {
        self.shared.buffer_bytes
    }
    /// A layer's jobs, in launch order; the previous layer's were finished.
    pub(super) fn start(&mut self, jobs: Vec<Job>) -> Result<()> {
        if self.poisoned || self.jobs != 0 || jobs.len() > MAX_JOBS {
            return Err(Error::InvalidProjectionShape);
        }
        if jobs.is_empty() {
            return Ok(());
        }
        self.generation = self.generation.wrapping_add(1) & !NON_FINITE;
        if self.generation == 0 {
            self.generation = 1;
        }
        self.jobs = jobs.len();
        self.issued = 0;
        self.shared.released.store(0, Ordering::Release);
        let mut wake = self.shared.wake.lock().map_err(|_| Error::ContextPoisoned)?;
        wake.jobs = Arc::from(jobs);
        wake.generation = self.generation;
        self.shared.head.store(
            (u64::from(self.generation) << 32) | ((self.jobs as u64) << 16),
            Ordering::Release,
        );
        drop(wake);
        self.shared.cv.notify_all();
        Ok(())
    }
    /// Job `j`'s staged bytes (`length` of them), once its copy is ready. `release` is polled while waiting: it
    /// returns how many issued jobs' DMAs have completed, in order (the helpers wait for those buffers).
    pub(super) fn wait(&mut self, j: usize, length: usize, mut release: impl FnMut() -> Result<usize>) -> Result<&[u8]> {
        if j >= self.jobs || j != self.issued || length > self.shared.buffer_bytes {
            return Err(Error::InvalidProjectionShape);
        }
        loop {
            let state = self.shared.ready[j].load(Ordering::Acquire);
            if state & !NON_FINITE == self.generation {
                if state & NON_FINITE != 0 {
                    return Err(Error::NonFiniteMmqOutput("routed expert weights"));
                }
                break;
            }
            let done = release()?;
            if done > self.shared.released.load(Ordering::Acquire) {
                self.shared.released.store(done, Ordering::Release);
            }
            thread::yield_now();
        }
        let base = self.shared.buffers[j % self.ring()];
        // SAFETY: the helper finished writing this buffer (Acquire above) and no helper writes it again before the
        // DMA the caller queues from it completed (`released`); the allocation outlives this borrow.
        Ok(unsafe { std::slice::from_raw_parts(base as *const u8, length) })
    }
    /// The caller queued job `j`'s DMA (and recorded its completion event).
    pub(super) fn issued(&mut self, j: usize) {
        self.issued = j + 1;
    }
    /// Jobs whose DMA has been queued.
    pub(super) fn issued_count(&self) -> usize {
        self.issued
    }
    /// No helper copies after this (the end of a layer, or an early return in the middle of one).
    pub(super) fn finish(&mut self) {
        self.shared.head.store(u64::from(self.generation) << 32, Ordering::Release);
        self.shared.released.store(usize::MAX / 2, Ordering::Release);
        while self.shared.active.load(Ordering::Acquire) != 0 {
            thread::yield_now();
        }
        self.jobs = 0;
        self.issued = 0;
    }
    /// Stop the helpers and unlock and free the buffers. The caller drained every DMA from them.
    pub(super) fn close(&mut self) -> Result<()> {
        self.finish();
        if let Ok(mut wake) = self.shared.wake.lock() {
            wake.quit = true;
        }
        self.shared.cv.notify_all();
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
        let mut result = Ok(());
        if let Some(api) = &self.api {
            for start in self.registered.drain(..) {
                result = crate::combine(result, api.unregister_at(start));
            }
        }
        if result.is_err() {
            // a buffer that may still be page-locked is never returned to the allocator
            self.poisoned = true;
            self.allocations.clear();
            return result;
        }
        for (pointer, layout) in self.allocations.drain(..) {
            // SAFETY: allocated above with this layout, unregistered, no helper or DMA uses it.
            unsafe { std::alloc::dealloc(pointer, layout) };
        }
        result
    }
}
impl Drop for HostStage {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scales_finite_matches_the_one_fp16_field_rule() {
        for (kind, block) in [(18u32, 98usize), (21, 110), (22, 82), (23, 136), (20, 18), (42, 18)] {
            let mut bytes = vec![0x11u8; block * 3];
            assert!(scales_finite(kind, &bytes));
            for bits in [0x7c00u16, 0x7e00, 0xfc00, 0x7c01, 0xffff] {
                bytes[block..block + 2].copy_from_slice(&bits.to_le_bytes());
                assert!(!scales_finite(kind, &bytes), "kind {kind} bits {bits:#x}");
            }
            bytes[block..block + 2].copy_from_slice(&0x7bffu16.to_le_bytes());
            assert!(scales_finite(kind, &bytes));
            assert!(!scales_finite(kind, &bytes[..block + 1]), "partial block");
        }
        assert!(!scales_finite(8, &[0u8; 34]));
    }
}
