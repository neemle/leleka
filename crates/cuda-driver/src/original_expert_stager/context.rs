//! Methods of `Context`: `original_expert_stager`, `original_file_expert_stager`, `open_original_stager`, `abandon_s...
//! Methods of `OriginalExpertStager`: `spawn_workers`. Functions: `shared_state`. Defines `StagerPlan`, `StagerTables`.

use super::{
    Arc, AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Condvar, Context, Error, FileExpertSourceLease, FileSource,
    HEADROOM, MAX_JOBS, Mutex, Ordering, OriginalExpertStager, OriginalStagerOptions, ResidentExpertBankLease,
    ResidentExpertBankMember, Result, SOURCE_CAP, Shared, Slot, Source, WORKER_STACK, Work, abi, combine, metadata,
    thread, worker,
};
use super::available_memory;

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
        self.open_original_stager(Source { lease: Some(lease), members, file: None }, options, host_allowance)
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
            Source { lease: None, members: Vec::new(), file: Some(FileSource { lease: std::rc::Rc::new(lease), map }) },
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
        let plan = StagerPlan::admit(&source, options, host_allowance)?;
        let api = Arc::new(abi::Api::load()?);
        let mut tables = StagerTables::allocate(&plan)?;
        let guard = self.enter().inspect_err(|_| {
            self.poison();
            self.retain_driver();
        })?;
        let op = tables.fill_slots(&api, &plan);
        let pop = guard.finish();
        if pop.is_err() {
            self.poison();
            self.retain_driver();
        }
        if let Err(primary) = combine(op, pop) {
            return self.abandon_slots(api, tables.slots, primary);
        }
        let mut owner = self.assemble_stager(api, source, plan, tables);
        let token = abi::Api::context_token(self.handle.ok_or(Error::ContextPoisoned)?);
        owner.spawn_workers(token, plan.threads)?;
        Ok(owner)
    }
    /// A failed slot provisioning: leak everything on an uncertain context, otherwise release what was made.
    fn abandon_slots<T>(&self, api: Arc<abi::Api>, mut slots: Vec<Slot>, primary: Error) -> Result<T> {
        if self.is_poisoned() {
            std::mem::forget(slots);
            std::mem::forget(api);
            self.retain_driver();
            return Err(primary);
        }
        let cleanup = self.destroy_slots(&api, &mut slots);
        if cleanup.is_err() {
            self.poison();
            self.retain_driver();
            std::mem::forget(slots);
            std::mem::forget(api);
        }
        combine(Err(primary), cleanup)
    }
    fn destroy_slots(&self, api: &abi::Api, slots: &mut [Slot]) -> Result<()> {
        let guard = self.enter()?;
        let mut result = Ok(());
        for slot in slots {
            if slot.event != 0 {
                result = combine(result, api.event_destroy(slot.event));
                slot.event = 0;
            }
            result = combine(result, api.free_buffer(&mut slot.buffer));
        }
        combine(result, guard.finish())
    }
    fn assemble_stager<'a>(
        &'a self,
        api: Arc<abi::Api>,
        source: Source,
        plan: StagerPlan,
        tables: StagerTables,
    ) -> OriginalExpertStager<'a> {
        let StagerTables { slots, worker_slots, raw_jobs, ready, workers } = tables;
        let shared = shared_state(raw_jobs, ready, worker_slots);
        OriginalExpertStager {
            context: self,
            api,
            source: Some(source),
            slots,
            shared,
            workers,
            flight: None,
            generation: 0,
            blob_bytes: plan.blob_bytes,
            host_bytes: plan.host_bytes,
            metadata_bytes: plan.metadata_bytes,
            closed: false,
            external: false,
            stream_events: None,
        }
    }
}
/// The state the copy workers share, with nothing published yet.
fn shared_state(raw_jobs: Vec<abi::CopyJob>, ready: Vec<AtomicU8>, worker_slots: Vec<abi::WorkerSlot>) -> Arc<Shared> {
    Arc::new(Shared {
        work: Mutex::new(Work { generation: 0, quit: false, jobs: raw_jobs }),
        cv: Condvar::new(),
        head: AtomicU64::new(0),
        issued: AtomicUsize::new(0),
        active: AtomicUsize::new(0),
        ready,
        started: AtomicUsize::new(0),
        failed: AtomicBool::new(false),
        error: Mutex::new(None),
        slots: worker_slots,
    })
}
impl OriginalExpertStager<'_> {
    /// Starts the copy workers and waits until all of them entered the context.
    fn spawn_workers(&mut self, token: usize, threads: usize) -> Result<()> {
        for _ in 0..threads {
            let api = self.api.clone();
            let shared = self.shared.clone();
            match thread::Builder::new().stack_size(WORKER_STACK).spawn(move || worker(api, shared, token)) {
                Ok(thread) => self.workers.push(thread),
                Err(_) => return combine(Err(Error::HostAllocation), self.close_inner()),
            }
        }
        while self.shared.started.load(Ordering::Acquire) < threads {
            if self.shared.failed.load(Ordering::Acquire) {
                let primary = self.shared.error();
                return combine(Err(primary), self.close_inner());
            }
            thread::yield_now();
        }
        Ok(())
    }
}
/// Ring and thread dimensions with the host bytes they charge.
#[derive(Clone, Copy)]
struct StagerPlan {
    blob_bytes: usize,
    ring: usize,
    threads: usize,
    metadata_bytes: usize,
    host_bytes: usize,
}
impl StagerPlan {
    fn admit(source: &Source, options: OriginalStagerOptions, host_allowance: usize) -> Result<Self> {
        let blob_bytes = source.validate()?;
        let (ring, threads) = options.dimensions();
        let metadata_bytes = metadata(ring, threads)?;
        let host_bytes = Self::host_bytes(blob_bytes, ring, threads, metadata_bytes)?;
        Self::admit_host(source, host_bytes, host_allowance)?;
        Ok(Self { blob_bytes, ring, threads, metadata_bytes, host_bytes })
    }
    fn host_bytes(blob_bytes: usize, ring: usize, threads: usize, metadata_bytes: usize) -> Result<usize> {
        let payload = blob_bytes.checked_mul(ring).ok_or(Error::BudgetExceeded)?;
        payload
            .checked_add(metadata_bytes)
            .and_then(|n| n.checked_add(WORKER_STACK * threads))
            .ok_or(Error::BudgetExceeded)
    }
    fn admit_host(source: &Source, host_bytes: usize, host_allowance: usize) -> Result<()> {
        if source
            .charge()
            .checked_add(u64::try_from(host_bytes).map_err(|_| Error::BudgetExceeded)?)
            .is_none_or(|n| n > SOURCE_CAP)
        {
            return Err(Error::BudgetExceeded);
        }
        if host_bytes > host_allowance
            || available_memory()? < host_bytes.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
}
/// The host tables a stager is built from, reserved up front so no later push allocates.
struct StagerTables {
    slots: Vec<Slot>,
    worker_slots: Vec<abi::WorkerSlot>,
    raw_jobs: Vec<abi::CopyJob>,
    ready: Vec<AtomicU8>,
    workers: Vec<thread::JoinHandle<()>>,
}
impl StagerTables {
    fn allocate(plan: &StagerPlan) -> Result<Self> {
        let (ring, threads) = (plan.ring, plan.threads);
        let mut slots = Vec::new();
        slots.try_reserve_exact(ring).map_err(|_| Error::HostAllocation)?;
        let mut worker_slots = Vec::new();
        worker_slots.try_reserve_exact(ring).map_err(|_| Error::HostAllocation)?;
        let mut raw_jobs = Vec::new();
        raw_jobs.try_reserve_exact(MAX_JOBS).map_err(|_| Error::HostAllocation)?;
        let mut ready = Vec::new();
        ready.try_reserve_exact(MAX_JOBS * 2).map_err(|_| Error::HostAllocation)?;
        ready.resize_with(MAX_JOBS * 2, || AtomicU8::new(0));
        let mut workers = Vec::new();
        workers.try_reserve_exact(threads).map_err(|_| Error::HostAllocation)?;
        let tables = Self { slots, worker_slots, raw_jobs, ready, workers };
        tables.reject_overcapacity(ring, threads)?;
        Ok(tables)
    }
    /// Reject allocator overcapacity before allocating CUDA resources/publishing jobs.
    fn reject_overcapacity(&self, ring: usize, threads: usize) -> Result<()> {
        if self.slots.capacity() > ring
            || self.worker_slots.capacity() > ring
            || self.raw_jobs.capacity() > MAX_JOBS
            || self.ready.capacity() > MAX_JOBS * 2
            || self.workers.capacity() > threads
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// One pinned buffer and event per ring slot, created inside the entered context.
    fn fill_slots(&mut self, api: &abi::Api, plan: &StagerPlan) -> Result<()> {
        for _ in 0..plan.ring {
            self.add_slot(api, plan.blob_bytes)?;
        }
        Ok(())
    }
    fn add_slot(&mut self, api: &abi::Api, blob_bytes: usize) -> Result<()> {
        let buffer = api.host_buffer(blob_bytes)?;
        // Account any fallback Vec overcapacity before event or worker publication.
        if buffer.capacity() > blob_bytes {
            let mut buffer = buffer;
            api.free_buffer(&mut buffer)?;
            return Err(Error::BudgetExceeded);
        }
        self.slots.push(Slot { buffer, event: 0 });
        let slot = self.slots.last_mut().ok_or(Error::InvalidSize)?;
        slot.event = api.event_create()?;
        self.worker_slots.push(slot.buffer.slot(slot.event));
        Ok(())
    }
}
