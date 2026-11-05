//! Moved out of the parent module by STRA-338: impl Context.

#[allow(unused_imports)]
use super::*;

impl Context<'_> {
    pub fn original_expert_stager(
        &self,
        lease: ResidentExpertBankLease,
        members: Vec<ResidentExpertBankMember>,
        options: OriginalStagerOptions,
        host_allowance: usize,
    ) -> Result<OriginalExpertStager<'_>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.open_original_stager(
            Source {
                lease: Some(lease),
                members,
                file: None,
            },
            options,
            host_allowance,
        )
    }
    pub fn original_file_expert_stager(
        &self,
        lease: FileExpertSourceLease,
        mut options: OriginalStagerOptions,
        host_allowance: usize,
    ) -> Result<OriginalExpertStager<'_>> {
        if options.thread_override.is_none() {
            options.thread_override = Some(32);
        }
        if options.ring_override.is_none() {
            options.ring_override = Some(4 * options.thread_override.unwrap_or(32).clamp(1, 32));
        }
        let map = abi::ExpertFileMap::open(&lease)?;
        self.open_original_stager(
            Source {
                lease: None,
                members: Vec::new(),
                file: Some(FileSource {
                    lease: std::rc::Rc::new(lease),
                    map,
                }),
            },
            options,
            host_allowance,
        )
    }
    pub(super) fn open_original_stager(
        &self,
        source: Source,
        options: OriginalStagerOptions,
        host_allowance: usize,
    ) -> Result<OriginalExpertStager<'_>> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let blob_bytes = source.validate()?;
        let (ring, threads) = options.dimensions();
        let metadata_bytes = metadata(ring, threads)?;
        let payload = blob_bytes.checked_mul(ring).ok_or(Error::BudgetExceeded)?;
        let host_bytes = payload
            .checked_add(metadata_bytes)
            .and_then(|n| n.checked_add(WORKER_STACK * threads))
            .ok_or(Error::BudgetExceeded)?;
        if source
            .charge()
            .checked_add(u64::try_from(host_bytes).map_err(|_| Error::BudgetExceeded)?)
            .is_none_or(|n| n > SOURCE_CAP)
        {
            return Err(Error::BudgetExceeded);
        }
        if host_bytes > host_allowance
            || available_memory()?
                < host_bytes
                    .checked_add(HEADROOM)
                    .ok_or(Error::BudgetExceeded)?
        {
            return Err(Error::BudgetExceeded);
        }
        let api = Arc::new(abi::Api::load()?);
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(ring)
            .map_err(|_| Error::HostAllocation)?;
        let mut worker_slots = Vec::new();
        worker_slots
            .try_reserve_exact(ring)
            .map_err(|_| Error::HostAllocation)?;
        let mut raw_jobs = Vec::new();
        raw_jobs
            .try_reserve_exact(MAX_JOBS)
            .map_err(|_| Error::HostAllocation)?;
        let mut ready = Vec::new();
        ready
            .try_reserve_exact(MAX_JOBS * 2)
            .map_err(|_| Error::HostAllocation)?;
        ready.resize_with(MAX_JOBS * 2, || AtomicU8::new(0));
        let mut workers = Vec::new();
        workers
            .try_reserve_exact(threads)
            .map_err(|_| Error::HostAllocation)?;
        // Reject allocator overcapacity before allocating CUDA resources/publishing jobs.
        if slots.capacity() > ring
            || worker_slots.capacity() > ring
            || raw_jobs.capacity() > MAX_JOBS
            || ready.capacity() > MAX_JOBS * 2
            || workers.capacity() > threads
        {
            return Err(Error::BudgetExceeded);
        }
        let guard = self.enter().inspect_err(|_| {
            self.poison();
            self.retain_driver();
        })?;
        let op = (|| {
            for _ in 0..ring {
                let buffer = api.host_buffer(blob_bytes)?;
                // Account any fallback Vec overcapacity before event or worker publication.
                if buffer.capacity() > blob_bytes {
                    let mut buffer = buffer;
                    api.free_buffer(&mut buffer)?;
                    return Err(Error::BudgetExceeded);
                }
                slots.push(Slot { buffer, event: 0 });
                let slot = slots.last_mut().ok_or(Error::InvalidSize)?;
                slot.event = api.event_create()?;
                worker_slots.push(slot.buffer.slot(slot.event));
            }
            Ok(())
        })();
        let pop = guard.finish();
        if pop.is_err() {
            self.poison();
            self.retain_driver();
        }
        let operation = combine(op, pop);
        if let Err(primary) = operation {
            if self.is_poisoned() {
                std::mem::forget(slots);
                std::mem::forget(api);
                self.retain_driver();
                return Err(primary);
            }
            let cleanup = (|| {
                let guard = self.enter()?;
                let mut result = Ok(());
                for slot in &mut slots {
                    if slot.event != 0 {
                        result = combine(result, api.event_destroy(slot.event));
                        slot.event = 0;
                    }
                    result = combine(result, api.free_buffer(&mut slot.buffer));
                }
                combine(result, guard.finish())
            })();
            if cleanup.is_err() {
                self.poison();
                self.retain_driver();
                std::mem::forget(slots);
                std::mem::forget(api);
            }
            return combine(Err(primary), cleanup);
        }
        let shared = Arc::new(Shared {
            work: Mutex::new(Work {
                generation: 0,
                quit: false,
                jobs: raw_jobs,
            }),
            cv: Condvar::new(),
            head: AtomicU64::new(0),
            issued: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            ready,
            started: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            slots: worker_slots,
        });
        let mut owner = OriginalExpertStager {
            context: self,
            api,
            source: Some(source),
            slots,
            shared,
            workers,
            flight: None,
            generation: 0,
            blob_bytes,
            host_bytes,
            metadata_bytes,
            closed: false,
            external: false,
            stream_events: None,
        };
        let token = abi::Api::context_token(self.handle.ok_or(Error::ContextPoisoned)?);
        for _ in 0..threads {
            let api = owner.api.clone();
            let shared = owner.shared.clone();
            match thread::Builder::new()
                .stack_size(WORKER_STACK)
                .spawn(move || worker(api, shared, token))
            {
                Ok(thread) => owner.workers.push(thread),
                Err(_) => return combine(Err(Error::HostAllocation), owner.close_inner()),
            }
        }
        while owner.shared.started.load(Ordering::Acquire) < threads {
            if owner.shared.failed.load(Ordering::Acquire) {
                let primary = owner.shared.error();
                return combine(Err(primary), owner.close_inner());
            }
            thread::yield_now();
        }
        Ok(owner)
    }
}
