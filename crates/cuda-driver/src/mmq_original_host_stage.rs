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
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Jobs of one layer at most (every routed expert).
const MAX_JOBS: usize = 512;

/// Bring-up: `LELEKA_BRINGUP_TRACE` and `LELEKA_STAGE_VERIFY` compare every staged buffer with its source when its DMA is released.
fn verify_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::bringup_trace_enabled() && std::env::var_os("LELEKA_STAGE_VERIFY").is_some())
}

/// One expert's three role slices (address, length, raw GGUF kind), copied back to back into one buffer.
#[derive(Clone, Copy)]
pub(super) struct Job {
    pub(super) pieces: [(usize, usize, u32); 3],
    /// Memory priority the helper reads these pages at (Windows; 0: leave the thread's default): see `layer_priority`.
    pub(super) priority: u8,
}

/// The default memory priority of a thread on Windows.
const NORMAL_PRIORITY: u8 = 5;
/// The priority of the layers whose experts are not meant to stay cached.
const LOW_PRIORITY: u8 = 1;
const LAYERS: usize = 48;

/// Memory priority for the page-cache pages of the experts a layer's helpers read (Windows only, `LELEKA_STAGE_PRIORITY=on|off|<GiB>`).
///
/// Every chunk of a long prompt reads every expert the GPU does not hold, layer 0 to 47, then starts again at layer 0. The file cache keeps
/// the most recently used pages, so a scan longer than the cache finds none of its pages again: with 10 GiB of cache and 40 GiB to read,
/// every chunk reads all 40 GiB from the drive. Reading the first layers at a low memory priority makes the memory manager repurpose their
/// pages first, so the pages of the last layers stay cached from one chunk to the next (measured with `wsrun-lvv/iobench.ps1`: a cyclic
/// scan of 12 GiB through ~7 GiB of cache took 3.0-3.7 s per pass without it and 0.8 s with it). The first `layers - n` layers read at
/// low priority, where `n` layers fit the budget: `LELEKA_STAGE_PRIORITY=<GiB>`, or with `on` 90 % of the available RAM less 2 GiB. Only
/// which pages the cache keeps changes, never a byte read or its order. Off unless asked for (until measured on the laptop).
pub(super) fn layer_priority(layer: usize, per_layer_bytes: usize) -> u8 {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        static MODE: OnceLock<Option<Option<u64>>> = OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("LELEKA_STAGE_PRIORITY").ok().as_deref() {
            Some("on") | Some("auto") | Some("1") => Some(None),
            Some(other) => other.parse::<f64>().ok().filter(|g| *g > 0.0).map(|g| Some((g * (1u64 << 30) as f64) as u64)),
            None => None,
        });
        let Some(fixed) = mode else { return 0 };
        let budget = match fixed {
            Some(bytes) => bytes,
            None => match libc::physical_memory() {
                Some((_, available)) => (available.saturating_sub(2 << 30) as f64 * 0.9) as u64,
                None => return 0,
            },
        };
        let high = (budget / per_layer_bytes.max(1) as u64) as usize;
        if layer + high < LAYERS { LOW_PRIORITY } else { NORMAL_PRIORITY }
    }
    #[cfg(not(windows))]
    {
        let _ = (layer, per_layer_bytes);
        0
    }
}

/// Set the calling thread's memory priority (a no-op off Windows).
fn apply_priority(priority: u8) {
    #[cfg(windows)]
    {
        let _ = libc::set_thread_memory_priority(u32::from(priority));
    }
    #[cfg(not(windows))]
    {
        let _ = priority;
    }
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
            // SeqCst: this successful claim and `HostStage::finish`'s `head` store / `active` load form a store-buffering
            // (Dekker) pair with `work`'s `active` increment; weaker orderings let `finish` read `active == 0` while a
            // helper's claim still read the pre-`finish` `head`, i.e. a copy from a bank the caller is about to release.
            match self.head.compare_exchange_weak(current, current + 1, Ordering::SeqCst, Ordering::Acquire) {
                Ok(_) => return Some(j),
                Err(actual) => current = actual,
            }
        }
    }
    /// `finish` (or a later generation) emptied the claim word: no job of generation `seen` may be copied any more.
    fn finished(&self, seen: u32) -> bool {
        let head = self.head.load(Ordering::Acquire);
        (head >> 32) as u32 != seen || (head >> 16) & 0xffff == 0
    }
    fn work(&self) {
        let mut seen = 0u32;
        let mut applied = NORMAL_PRIORITY;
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
                self.active.fetch_add(1, Ordering::SeqCst); // before the claim; pairs with `finish` (see `claim`)
                let Some(j) = self.claim(seen) else {
                    self.active.fetch_sub(1, Ordering::AcqRel);
                    break;
                };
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
                cancelled |= self.finished(seen);
                if !cancelled {
                    let job = jobs[j];
                    let wanted = if job.priority == 0 { NORMAL_PRIORITY } else { job.priority };
                    if wanted != applied {
                        apply_priority(wanted);
                        applied = wanted;
                    }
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
    /// bytes job `j`'s helper copies into its buffer (sum of its pieces): all `wait` may hand out
    sizes: Vec<usize>,
    issued: usize,
    poisoned: bool,
    /// `LELEKA_STAGE_VERIFY` (bring-up): the layer's jobs, kept to compare each buffer with its source before the buffer is released
    job_list: Option<Arc<[Job]>>,
    verified: usize,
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
            sizes: Vec::new(),
            issued: 0,
            poisoned: false,
            job_list: None,
            verified: 0,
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
        let mut sizes = Vec::new();
        sizes.try_reserve_exact(jobs.len()).map_err(|_| Error::HostAllocation)?;
        for job in &jobs {
            sizes.push(job.pieces.iter().try_fold(0usize, |n, piece| n.checked_add(piece.1)).ok_or(Error::InvalidSize)?);
        }
        self.sizes = sizes;
        self.generation = self.generation.wrapping_add(1) & !NON_FINITE;
        if self.generation == 0 {
            self.generation = 1;
        }
        self.jobs = jobs.len();
        self.issued = 0;
        self.shared.released.store(0, Ordering::Release);
        let mut wake = self.shared.wake.lock().map_err(|_| Error::ContextPoisoned)?;
        let list: Arc<[Job]> = Arc::from(jobs);
        if verify_enabled() {
            self.job_list = Some(Arc::clone(&list));
            self.verified = 0;
        }
        wake.jobs = list;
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
    /// returns how many issued jobs' DMAs have completed, in order (the helpers wait for those buffers). `length`
    /// may not exceed what the job's helper copied: the buffers are uninitialised page-locked memory.
    pub(super) fn wait(&mut self, j: usize, length: usize, mut release: impl FnMut() -> Result<usize>) -> Result<&[u8]> {
        if j >= self.jobs || j != self.issued || length > self.shared.buffer_bytes || length > self.sizes[j] {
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
                self.verify_released(done);
                self.shared.released.store(done, Ordering::Release);
            }
            thread::yield_now();
        }
        let base = self.shared.buffers[j % self.ring()];
        // SAFETY: the helper finished writing this buffer (Acquire above) and no helper writes it again before the
        // DMA the caller queues from it completed (`released`); the allocation outlives this borrow.
        Ok(unsafe { std::slice::from_raw_parts(base as *const u8, length) })
    }
    /// `LELEKA_STAGE_VERIFY`: jobs below `done` finished their DMA; their buffers must still hold exactly the source bytes
    /// (nothing may write a buffer between its fill and the release), else a helper or a reuse raced the DMA.
    fn verify_released(&mut self, done: usize) {
        let Some(list) = self.job_list.as_ref() else { return };
        let ring = self.ring();
        while self.verified < done.min(list.len()) {
            let j = self.verified;
            self.verified += 1;
            let base = self.shared.buffers[j % ring];
            let mut offset = 0usize;
            for (piece, (address, length, _)) in list[j].pieces.iter().copied().enumerate() {
                // SAFETY: same contract as the helpers' copy: the source lies in the bank the ring retains, the buffer is
                // this job's (not yet released, so no helper has been allowed to reuse it).
                let (source, buffer) = unsafe {
                    (
                        std::slice::from_raw_parts(address as *const u8, length),
                        std::slice::from_raw_parts((base + offset) as *const u8, length),
                    )
                };
                if source != buffer {
                    let at = source.iter().zip(buffer).position(|(a, b)| a != b).unwrap_or(0);
                    eprintln!(
                        "STAGE-VERIFY MISMATCH generation {} job {j} piece {piece} (of {} bytes): first differing byte {at}, source {:#04x} buffer {:#04x}",
                        self.generation, length, source[at], buffer[at]
                    );
                }
                offset += length;
            }
        }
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
        // SeqCst on this store and the `active` loads below: see `Shared::claim` (store-buffering pair).
        self.shared.head.store(u64::from(self.generation) << 32, Ordering::SeqCst);
        self.shared.released.store(usize::MAX / 2, Ordering::Release);
        while self.shared.active.load(Ordering::SeqCst) != 0 {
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

    /// A stage over zeroed heap buffers and no CUDA: the helper protocol (claims, ring reuse, `finish`) is host code.
    fn manual_stage(ring: usize, buffer_bytes: usize, threads: usize) -> HostStage {
        let layout = std::alloc::Layout::from_size_align(buffer_bytes.next_multiple_of(4096), 4096).unwrap();
        let mut allocations = Vec::new();
        let mut buffers = Vec::new();
        for _ in 0..ring {
            // SAFETY: non-zero size, valid power-of-two alignment.
            let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
            assert!(!pointer.is_null());
            allocations.push((pointer, layout));
            buffers.push(pointer as usize);
        }
        let shared = Arc::new(Shared {
            wake: Mutex::new(Wake { generation: 0, jobs: Arc::from(Vec::new()), quit: false }),
            cv: Condvar::new(),
            head: AtomicU64::new(0),
            ready: (0..MAX_JOBS).map(|_| AtomicU32::new(0)).collect(),
            released: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            buffers: buffers.into_boxed_slice(),
            buffer_bytes,
        });
        let handles = (0..threads)
            .map(|_| {
                let shared = Arc::clone(&shared);
                thread::spawn(move || shared.work())
            })
            .collect();
        HostStage {
            shared,
            threads: handles,
            allocations,
            registered: Vec::new(),
            api: None,
            generation: 0,
            jobs: 0,
            sizes: Vec::new(),
            issued: 0,
            poisoned: false,
            job_list: None,
            verified: 0,
        }
    }
    /// Three Q2_0/IQ4_NL-sized (kind 20, 18-byte) blocks with a finite FP16 scale (1.0) and `fill` payload.
    fn blocks(fill: u8) -> Vec<u8> {
        let mut bytes = vec![fill; 54];
        for block in bytes.as_chunks_mut::<18>().0.iter_mut() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        bytes
    }
    fn job(bytes: &[u8]) -> Job {
        let piece = |i: usize| (bytes[i * 18..].as_ptr() as usize, 18, 20);
        Job { pieces: [piece(0), piece(1), piece(2)], priority: 0 }
    }

    /// `wait` hands out `length` bytes of a page-locked buffer that production allocates uninitialised: a length
    /// beyond what the job's helper copied would expose bytes nobody wrote (or a previous job's).
    #[test]
    fn wait_refuses_a_length_beyond_the_bytes_the_job_copied() {
        let mut stage = manual_stage(2, 108, 2);
        let (a, b) = (blocks(0x11), blocks(0x22));
        stage.start(vec![job(&a), job(&b)]).unwrap();
        assert_eq!(stage.wait(0, 54, || Ok(0)).unwrap(), &a[..]);
        stage.issued(0);
        assert!(stage.wait(1, 108, || Ok(0)).is_err(), "108 bytes of a 54-byte job");
        assert_eq!(stage.wait(1, 54, || Ok(0)).unwrap(), &b[..]);
        stage.issued(1);
        stage.finish();
        stage.close().unwrap();
    }

    /// `finish` is also the early-return path of a layer whose earlier DMAs may still be reading the ring. A helper
    /// already holding job 2's claim but waiting for buffer 0's DMA (`released`) must be cancelled by it, not
    /// released by `finish`'s own `released = MAX` store into overwriting that buffer.
    #[test]
    fn finish_cancels_a_helper_that_waits_for_a_buffer_still_being_read() {
        let mut stage = manual_stage(2, 54, 3);
        let (a, b, c) = (blocks(0x11), blocks(0x22), blocks(0x33));
        stage.start(vec![job(&a), job(&b), job(&c)]).unwrap();
        assert_eq!(stage.wait(0, 54, || Ok(0)).unwrap(), &a[..]);
        stage.issued(0);
        assert_eq!(stage.wait(1, 54, || Ok(0)).unwrap(), &b[..]);
        stage.issued(1);
        // all three claimed: job 2 spins on `released > 0` (job 0's DMA never completes here)
        while stage.shared.head.load(Ordering::Acquire) & 0xffff != 3 {
            thread::yield_now();
        }
        thread::sleep(std::time::Duration::from_millis(50));
        stage.finish();
        // SAFETY: `finish` returned with `active == 0`: no helper touches the buffer any more.
        let buffer = unsafe { std::slice::from_raw_parts(stage.shared.buffers[0] as *const u8, 54) };
        assert_eq!(buffer, &a[..], "job 2 must not copy into buffer 0 after finish");
        assert_eq!(stage.shared.ready[2].load(Ordering::Acquire), 0);
        stage.close().unwrap();
    }

    /// `finish` must not return while a helper that claimed a job BEFORE it can still read the bank (the caller releases
    /// the bank right after). That is a store-buffering (Dekker) pair -- `finish`: store `head`, load `active`; helper:
    /// increment `active`, claim from `head` -- which needs SeqCst on all four accesses. The window is a few nanoseconds, so
    /// this is a statistical guard: the bank is poisoned (scale bytes 0xff) right after `finish`, and a straggler's late copy
    /// would show up as 0xff bytes in a ring buffer. HONEST LIMIT: with the four orderings reverted to AcqRel/Release/Acquire
    /// it did not fail in 80 runs x 4000 rounds on an i9-11900H, whereas deleting the `active` wait in `finish` failed 2 of 40 runs:
    /// it guards gross regressions, not the store-buffering window itself; that rests on the memory-model argument.
    #[test]
    fn finish_leaves_no_helper_copying_from_a_released_bank() {
        const JOBS: usize = 8; // == ring: every claimed job copies at once (no waiting for a DMA)
        let mut stage = manual_stage(JOBS, 54, 6);
        for round in 0..4000usize {
            let mut bank: Vec<Vec<u8>> = (0..JOBS).map(|_| blocks(0x11)).collect();
            let jobs: Vec<Job> = bank.iter().map(|bytes| job(bytes)).collect();
            stage.start(jobs).unwrap();
            // sweep `finish` across the helpers' wake-up and claim window (0..~40 us)
            for _ in 0..(round * 7919) % 1000 {
                std::hint::spin_loop();
            }
            stage.finish();
            for bytes in &mut bank {
                bytes.fill(0xff);
            }
            // give a (buggy) straggler time to complete the copy it started
            for _ in 0..50 {
                std::hint::spin_loop();
            }
            for &buffer in stage.shared.buffers.iter() {
                // SAFETY: `finish` returned with `active == 0`, so no helper may touch the ring buffers any more.
                let bytes = unsafe { std::slice::from_raw_parts(buffer as *const u8, 54) };
                assert!(!bytes.contains(&0xff), "round {round}: a helper copied from the bank after finish returned");
            }
        }
        stage.close().unwrap();
    }
}
