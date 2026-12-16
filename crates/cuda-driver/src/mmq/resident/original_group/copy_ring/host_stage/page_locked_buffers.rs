//! HostStage: the page-locked ring buffers and helper threads that stage pageable experts on the host ahead of their
//! DMA, plus the STAGE_VERIFY check that a released buffer still equals its source. Drop stops helpers and frees them.

use super::{
    Arc, AtomicU32, AtomicU64, AtomicUsize, Condvar, Error, HostStage, Job, MAX_JOBS, Mutex, NON_FINITE, Ordering,
    Result, Shared, Wake, api, thread, verify_enabled,
};

impl HostStage {
    /// `ring` page-locked buffers of `buffer_bytes`, `threads` helpers (prefill.cpp: 4 threads and 16 buffers,
    /// 32 and 128 when the experts are read in place from the model files; `LELEKA_STAGER_THREADS` /
    /// `LELEKA_STAGER_RING` override). The caller's Context must be current (page-locking).
    pub(in super::super) fn new(buffer_bytes: usize, files: bool) -> Result<Self> {
        let (threads, ring) = Self::stager_sizes(files);
        if buffer_bytes == 0 {
            return Err(Error::InvalidSize);
        }
        let page = api::page_size()?;
        let bytes = buffer_bytes.next_multiple_of(page);
        let layout = std::alloc::Layout::from_size_align(bytes, page).map_err(|_| Error::InvalidSize)?;
        let mut owner = Self::unstarted(buffer_bytes);
        owner.api = Some(api::MappedApi::load()?);
        let buffers = owner.allocate_ring(layout, ring)?;
        owner.register_ring()?;
        Arc::get_mut(&mut owner.shared).ok_or(Error::ContextPoisoned)?.buffers = buffers.into_boxed_slice();
        owner.spawn_helpers(threads)?;
        Ok(owner)
    }
    /// (helper threads, ring buffers) from the environment and the machine.
    fn stager_sizes(files: bool) -> (usize, usize) {
        let atoi = |name: &str| crate::settings::var(name).ok().and_then(|v| v.trim().parse::<i64>().ok());
        let hw = thread::available_parallelism().map_or(1, usize::from);
        let threads = match atoi("LELEKA_STAGER_THREADS") {
            Some(t) => t.clamp(1, 32) as usize,
            None if files => 32,
            None => (hw / 4).clamp(2, 4),
        };
        let ring = match atoi("LELEKA_STAGER_RING") {
            Some(r) => r.clamp(2, 256) as usize,
            None if files => 4 * threads,
            None => 16,
        };
        (threads, ring)
    }
    fn unstarted(buffer_bytes: usize) -> Self {
        Self {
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
        }
    }
    /// `ring` page-aligned allocations of `layout`; returns their addresses.
    fn allocate_ring(&mut self, layout: std::alloc::Layout, ring: usize) -> Result<Vec<usize>> {
        let mut buffers = Vec::with_capacity(ring);
        for _ in 0..ring {
            // SAFETY: non-zero size, valid power-of-two alignment.
            let pointer = unsafe { std::alloc::alloc(layout) };
            if pointer.is_null() {
                return Err(Error::HostAllocation);
            }
            self.allocations.push((pointer, layout));
            buffers.push(pointer as usize);
        }
        Ok(buffers)
    }
    fn register_ring(&mut self) -> Result<()> {
        for &(pointer, layout) in &self.allocations {
            self.api.as_ref().ok_or(Error::ContextPoisoned)?.register_staging(pointer as usize, layout.size())?;
            self.registered.push(pointer as usize);
        }
        Ok(())
    }
    fn spawn_helpers(&mut self, threads: usize) -> Result<()> {
        for _ in 0..threads {
            let shared = Arc::clone(&self.shared);
            let handle = thread::Builder::new()
                .name("leleka-stager".into())
                .stack_size(256 * 1024)
                .spawn(move || shared.work())
                .map_err(|_| Error::HostAllocation)?;
            self.threads.push(handle);
        }
        Ok(())
    }
    pub(in super::super) fn ring(&self) -> usize {
        self.shared.buffers.len()
    }
    pub(in super::super) fn buffer_bytes(&self) -> usize {
        self.shared.buffer_bytes
    }
    /// A layer's jobs, in launch order; the previous layer's were finished.
    pub(in super::super) fn start(&mut self, jobs: Vec<Job>) -> Result<()> {
        if self.poisoned || self.jobs != 0 || jobs.len() > MAX_JOBS {
            return Err(Error::InvalidProjectionShape);
        }
        if jobs.is_empty() {
            return Ok(());
        }
        self.sizes = Self::job_sizes(&jobs)?;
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
        self.shared.head.store((u64::from(self.generation) << 32) | ((self.jobs as u64) << 16), Ordering::Release);
        drop(wake);
        self.shared.cv.notify_all();
        Ok(())
    }
    /// The total bytes of every job's pieces.
    fn job_sizes(jobs: &[Job]) -> Result<Vec<usize>> {
        let mut sizes = Vec::new();
        sizes.try_reserve_exact(jobs.len()).map_err(|_| Error::HostAllocation)?;
        for job in jobs {
            sizes
                .push(job.pieces.iter().try_fold(0usize, |n, piece| n.checked_add(piece.1)).ok_or(Error::InvalidSize)?);
        }
        Ok(sizes)
    }
    /// Job `j`'s staged bytes (`length` of them), once its copy is ready. `release` is polled while waiting: it
    /// returns how many issued jobs' DMAs have completed, in order (the helpers wait for those buffers). `length`
    /// may not exceed what the job's helper copied: the buffers are uninitialised page-locked memory.
    pub(in super::super) fn wait(
        &mut self,
        j: usize,
        length: usize,
        mut release: impl FnMut() -> Result<usize>,
    ) -> Result<&[u8]> {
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
    /// `LELEKA_STAGE_VERIFY`: jobs below `done` finished their DMA; their buffers must still hold exactly the source
    /// bytes (nothing may write a buffer between its fill and the release), else a helper or a reuse raced the DMA.
    pub(super) fn verify_released(&mut self, done: usize) {
        let Some(list) = self.job_list.as_ref() else { return };
        let ring = self.ring();
        while self.verified < done.min(list.len()) {
            let j = self.verified;
            self.verified += 1;
            let base = self.shared.buffers[j % ring];
            let mut offset = 0usize;
            for (piece, (address, length, _)) in list[j].pieces.iter().copied().enumerate() {
                // SAFETY: same contract as the helpers' copy: the source lies in the bank the ring retains, the
                // buffer is this job's (not yet released, so no helper has been allowed to reuse it).
                let (source, buffer) = unsafe {
                    (
                        std::slice::from_raw_parts(address as *const u8, length),
                        std::slice::from_raw_parts((base + offset) as *const u8, length),
                    )
                };
                if source != buffer {
                    self.report_mismatch((j, piece), source, buffer);
                }
                offset += length;
            }
        }
    }
    /// One STAGE-VERIFY line for the first byte where job `j`'s piece differs from its source.
    fn report_mismatch(&self, (j, piece): (usize, usize), source: &[u8], buffer: &[u8]) {
        let at = source.iter().zip(buffer).position(|(a, b)| a != b).unwrap_or(0);
        eprintln!(
            "STAGE-VERIFY MISMATCH generation {} job {j} piece {piece} (of {} bytes): first differing byte {at}, \
             source {:#04x} buffer {:#04x}",
            self.generation,
            source.len(),
            source[at],
            buffer[at]
        );
    }
    /// The caller queued job `j`'s DMA (and recorded its completion event).
    pub(in super::super) fn issued(&mut self, j: usize) {
        self.issued = j + 1;
    }
    /// Jobs whose DMA has been queued.
    pub(in super::super) fn issued_count(&self) -> usize {
        self.issued
    }
    /// No helper copies after this (the end of a layer, or an early return in the middle of one).
    pub(in super::super) fn finish(&mut self) {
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
    pub(in super::super) fn close(&mut self) -> Result<()> {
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
