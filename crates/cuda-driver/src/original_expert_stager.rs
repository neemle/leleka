//! Literal Original prefill.cpp166..294 durable-source Stager. The actor owns
//! the genuine source directory and every asynchronous destination until drain.
//! This is byte transport only, never finite/current-row/expert-hit authority.
use crate::ffi::original_stager as abi;
use crate::{Context, DeviceBuffer, Error, OriginalGpuStream, Result, combine};
use leleka_model_format::qwen4exp::{
    FileExpertSourceLease, LayerRole, ResidentExpertBankLease, ResidentExpertBankMember,
    ResidentExpertBankSpan, TensorRole,
};
use std::{
    io::Read,
    mem::size_of,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};
const MAX_JOBS: usize = 48 * 512;
const WORKER_STACK: usize = 8 * 1024 * 1024;
const HEADROOM: usize = 8 * 1024 * 1024 * 1024;
const SOURCE_CAP: u64 = 52 * 1024 * 1024 * 1024;
const META_CAP: usize = 16 * 1024 * 1024;
/// Literal host ring/thread defaults. These options do not select stream_all.
#[derive(Clone, Copy, Debug, Default)]
pub struct OriginalStagerOptions {
    pub ring_override: Option<i32>,
    pub thread_override: Option<i32>,
}
impl OriginalStagerOptions {
    pub fn from_environment() -> Self {
        fn atoi(text: &str) -> i32 {
            let mut b = text.trim_start().bytes().peekable();
            let negative = b.peek() == Some(&b'-');
            if b.peek().is_some_and(|c| *c == b'-' || *c == b'+') {
                b.next();
            }
            let mut value = 0i32;
            while let Some(c @ b'0'..=b'9') = b.next() {
                value = value.saturating_mul(10).saturating_add(i32::from(c - b'0'));
            }
            if negative {
                value.saturating_neg()
            } else {
                value
            }
        }
        Self {
            ring_override: std::env::var("STRATA_STAGER_RING")
                .ok()
                .as_deref()
                .map(atoi),
            thread_override: std::env::var("STRATA_STAGER_THREADS")
                .ok()
                .as_deref()
                .map(atoi),
        }
    }
    fn dimensions(self) -> (usize, usize) {
        let hw = thread::available_parallelism().map_or(1, usize::from);
        (
            self.ring_override.unwrap_or(16).clamp(2, 256) as usize,
            self.thread_override
                .map_or((hw / 4).clamp(2, 4), |t| t.clamp(1, 32) as usize),
        )
    }
}
/// Genuine complete expert G/U/D extents, in Original blob concatenation order.
/// Each opaque span is checked against the retained admitted 144-bank directory.
pub struct OriginalStagerJob {
    spans: Option<[ResidentExpertBankSpan; 3]>,
    file: Option<(u8, u32)>,
}
impl OriginalStagerJob {
    pub fn new(spans: [ResidentExpertBankSpan; 3]) -> Self {
        Self {
            spans: Some(spans),
            file: None,
        }
    }
    pub fn layer(&self) -> Result<u8> {
        if let Some((layer, _)) = self.file {
            return Ok(layer);
        }
        match self.spans.as_ref().ok_or(Error::InvalidQwenShape)?[0].role() {
            TensorRole::Layer { layer, .. } => Ok(layer),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    pub fn expert(&self) -> u32 {
        self.file.map_or_else(
            || self.spans.as_ref().map_or(512, |s| s[0].expert()),
            |(_, e)| e,
        )
    }
}
struct FileSource {
    lease: std::rc::Rc<FileExpertSourceLease>,
    map: abi::ExpertFileMap,
}
struct Source {
    lease: Option<ResidentExpertBankLease>,
    members: Vec<ResidentExpertBankMember>,
    file: Option<FileSource>,
}
impl Source {
    fn charge(&self) -> u64 {
        self.lease.as_ref().map_or_else(
            || {
                self.file.as_ref().map_or(0, |f| {
                    (f.lease.metadata_bytes() as u64)
                        .saturating_add(std::mem::size_of::<FileSource>() as u64)
                        .saturating_add((2 * std::mem::size_of::<usize>()) as u64)
                })
            },
            ResidentExpertBankLease::charged_source_bytes,
        )
    }
    fn raw_at(&self, layer: u8, expert: u32, capacity: usize) -> Result<abi::CopyJob> {
        if layer >= 48 || expert >= 512 {
            return Err(Error::InvalidSize);
        }
        let roles = [
            LayerRole::FfnGateExperts,
            LayerRole::FfnUpExperts,
            LayerRole::FfnDownExperts,
        ];
        let mut parts: [&[u8]; 3] = [&[]; 3];
        for (i, r) in roles.into_iter().enumerate() {
            if let Some(file) = &self.file {
                let m = file
                    .lease
                    .member(layer, r)
                    .map_err(|_| Error::InvalidSize)?;
                let offset = (expert as u64)
                    .checked_mul(m.expert_bytes() as u64)
                    .ok_or(Error::InvalidSize)?;
                parts[i] = file.map.part(
                    m.absolute_start()
                        .checked_add(offset)
                        .ok_or(Error::InvalidSize)?,
                    m.expert_bytes(),
                )?;
            } else {
                let m = self
                    .members
                    .get(usize::from(layer) * 3 + i)
                    .ok_or(Error::InvalidSize)?;
                if m.role() != (TensorRole::Layer { layer, role: r }) {
                    return Err(Error::InvalidQwenShape);
                }
                let n = m.bytes().len() / 512;
                let first = (expert as usize).checked_mul(n).ok_or(Error::InvalidSize)?;
                parts[i] = m.bytes().get(first..first + n).ok_or(Error::InvalidSize)?;
            }
        }
        abi::CopyJob::from_slices(parts, capacity)
    }
    fn validate(&self) -> Result<usize> {
        if let Some(f) = &self.file {
            f.lease.validate_current().map_err(|_| Error::InvalidSize)?;
            let mut maximum = 0;
            for l in 0..48u8 {
                let mut n = 0usize;
                for r in [
                    LayerRole::FfnGateExperts,
                    LayerRole::FfnUpExperts,
                    LayerRole::FfnDownExperts,
                ] {
                    n = n
                        .checked_add(
                            f.lease
                                .member(l, r)
                                .map_err(|_| Error::InvalidSize)?
                                .expert_bytes(),
                        )
                        .ok_or(Error::InvalidSize)?;
                }
                maximum = maximum.max(n);
            }
            return Ok(maximum);
        }
        if self.lease.as_ref().ok_or(Error::InvalidSize)?.bank_count() != 144
            || self.members.len() != 144
            || self.members.capacity() > 144
        {
            return Err(Error::InvalidQwenShape);
        }
        let mut maximum = 0usize;
        for layer in 0..48u8 {
            let mut bytes = 0usize;
            for (index, role) in [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ]
            .into_iter()
            .enumerate()
            {
                let m = &self.members[usize::from(layer) * 3 + index];
                if m.role() != (TensorRole::Layer { layer, role })
                    || !m.belongs_to_lease(self.lease.as_ref().ok_or(Error::InvalidSize)?)
                    || m.bytes().is_empty()
                    || m.bytes().len() % 512 != 0
                {
                    return Err(Error::InvalidQwenShape);
                }
                bytes = bytes
                    .checked_add(m.bytes().len() / 512)
                    .ok_or(Error::InvalidSize)?;
            }
            maximum = maximum.max(bytes);
        }
        Ok(maximum)
    }
    fn job(&self, j: &OriginalStagerJob, capacity: usize) -> Result<abi::CopyJob> {
        let layer = j.layer()?;
        let expert = j.expert();
        if let Some(file) = &self.file {
            if j.file != Some((layer, expert)) || layer >= 48 || expert >= 512 {
                return Err(Error::InvalidSize);
            }
            let roles = [
                LayerRole::FfnGateExperts,
                LayerRole::FfnUpExperts,
                LayerRole::FfnDownExperts,
            ];
            let mut parts: [&[u8]; 3] = [&[]; 3];
            for (i, r) in roles.into_iter().enumerate() {
                let m = file
                    .lease
                    .member(layer, r)
                    .map_err(|_| Error::InvalidSize)?;
                let absolute = m
                    .absolute_start()
                    .checked_add(
                        (expert as u64)
                            .checked_mul(m.expert_bytes() as u64)
                            .ok_or(Error::InvalidSize)?,
                    )
                    .ok_or(Error::InvalidSize)?;
                parts[i] = file.map.part(absolute, m.expert_bytes())?;
            }
            return abi::CopyJob::from_slices(parts, capacity);
        }
        if layer >= 48 || expert >= 512 {
            return Err(Error::InvalidQwenShape);
        }
        let spans = j.spans.as_ref().ok_or(Error::InvalidSize)?;
        for (i, span) in spans.iter().enumerate() {
            let member = &self.members[usize::from(layer) * 3 + i];
            let bytes = member.bytes().len() / 512;
            if !span.belongs_to(member)
                || span.role() != member.role()
                || span.expert() != expert
                || span.bytes().len() != bytes
                || span.offset()
                    != bytes
                        .checked_mul(expert as usize)
                        .ok_or(Error::InvalidSize)?
            {
                return Err(Error::InvalidQwenShape);
            }
        }
        abi::CopyJob::from_slices(
            [spans[0].bytes(), spans[1].bytes(), spans[2].bytes()],
            capacity,
        )
    }
}
struct Work {
    generation: u32,
    quit: bool,
    jobs: Vec<abi::CopyJob>,
}
struct Shared {
    work: Mutex<Work>,
    cv: Condvar,
    head: AtomicU64,
    issued: AtomicUsize,
    active: AtomicUsize,
    ready: Vec<AtomicU8>,
    started: AtomicUsize,
    failed: AtomicBool,
    error: Mutex<Option<Error>>,
    slots: Vec<abi::WorkerSlot>,
}
impl Shared {
    fn fail(&self, error: Error) {
        self.failed.store(true, Ordering::Release);
        if let Ok(mut first) = self.error.lock() {
            if first.is_none() {
                *first = Some(error);
            }
        }
        self.cv.notify_all();
    }
    fn error(&self) -> Error {
        self.error
            .lock()
            .ok()
            .and_then(|mut e| e.take())
            .unwrap_or(Error::ContextPoisoned)
    }
    fn claim(&self, generation: u32) -> Option<usize> {
        let mut cur = self.head.load(Ordering::Acquire);
        loop {
            if (cur >> 32) as u32 != generation {
                return None;
            }
            let n = ((cur >> 16) & 0xffff) as usize;
            let j = (cur & 0xffff) as usize;
            if j >= n {
                return None;
            }
            // SeqCst on the success path: see `enter_claim`.
            match self
                .head
                .compare_exchange_weak(cur, cur + 1, Ordering::SeqCst, Ordering::Acquire)
            {
                Ok(_) => return Some(j),
                Err(next) => cur = next,
            }
        }
    }
    /// A worker's claim prologue: `active` is raised BEFORE `head` is read (Original finish's fence). Together with
    /// `stop` this is a store-buffering (Dekker) pair -- `stop`: store `head`, load `active`; worker: increment
    /// `active`, claim from `head` -- so all four accesses must be SeqCst. With Release/Acquire a worker can claim from
    /// the pre-`stop` `head` while `stop` still reads `active == 0`, and then copy from sources (mapped file, retained
    /// banks) that the caller releases as soon as `stop` returns.
    fn enter_claim(&self, generation: u32) -> Option<(Active<'_>, usize)> {
        self.active.fetch_add(1, Ordering::SeqCst);
        let active = Active(self);
        let j = self.claim(generation)?; // no claim: `active` drops here
        Some((active, j))
    }
    fn stop(&self, generation: u32) {
        self.head
            .store(u64::from(generation) << 32, Ordering::SeqCst);
        self.issued.store(1 << 30, Ordering::Release);
        while self.active.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }
    }
}
struct Active<'a>(&'a Shared);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::AcqRel);
    }
}
fn worker(api: Arc<abi::Api>, shared: Arc<Shared>, context: usize) {
    if let Err(error) = api.worker_enter(context) {
        shared.fail(error);
        return;
    }
    shared.started.fetch_add(1, Ordering::Release);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut seen = 0;
        loop {
            {
                let mut work = shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
                while !work.quit
                    && !shared.failed.load(Ordering::Acquire)
                    && work.generation == seen
                {
                    work = shared.cv.wait(work).map_err(|_| Error::ContextPoisoned)?;
                }
                if work.quit || shared.failed.load(Ordering::Acquire) {
                    return Ok(());
                }
                seen = work.generation;
            }
            loop {
                // Active precedes the generation CAS, exactly Original finish's fence.
                let Some((active, j)) = shared.enter_claim(seen) else {
                    break;
                };
                if shared.failed.load(Ordering::Acquire) {
                    return Err(Error::ContextPoisoned);
                }
                let slot = shared.slots[j % shared.slots.len()];
                if j >= shared.slots.len() {
                    while shared.issued.load(Ordering::Acquire) <= j - shared.slots.len() {
                        if shared.failed.load(Ordering::Acquire) {
                            return Err(Error::ContextPoisoned);
                        }
                        thread::yield_now();
                    }
                    if shared.failed.load(Ordering::Acquire) {
                        return Err(Error::ContextPoisoned);
                    }
                    api.event_sync(slot.event)?;
                }
                if shared.failed.load(Ordering::Acquire) {
                    return Err(Error::ContextPoisoned);
                }
                let job = {
                    let work = shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
                    *work.jobs.get(j).ok_or(Error::InvalidSize)?
                };
                job.copy_to(slot)?;
                shared.ready[j].store(1, Ordering::Release);
                drop(active);
            }
        }
    }));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => shared.fail(error),
        Err(_) => shared.fail(Error::InvalidDriverValue("Original Stager worker panic")),
    }
    if let Err(error) = api.worker_leave(context) {
        shared.fail(error);
    }
}
struct Slot {
    buffer: abi::HostBuffer,
    event: usize,
}
struct Flight<'ctx> {
    jobs: Vec<OriginalStagerJob>,
    destinations: Vec<DeviceBuffer<'ctx>>,
    stream: OriginalGpuStream<'ctx>,
    next: usize,
    drained: bool,
}
/// Not Send: actual Context and Rc bank owners never leave the actor. Workers
/// retain only the private immutable ABI table and validated integer addresses.
pub struct OriginalExpertStager<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Arc<abi::Api>,
    source: Option<Source>,
    slots: Vec<Slot>,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    flight: Option<Flight<'ctx>>,
    generation: u32,
    blob_bytes: usize,
    host_bytes: usize,
    metadata_bytes: usize,
    closed: bool,
    external: bool,
    stream_events: Option<Arc<stream_all::EventBank>>,
}
#[cfg(windows)]
fn available_memory() -> Result<usize> {
    libc::physical_memory()
        .and_then(|(_, available)| usize::try_from(available).ok())
        .filter(|n| *n > 0)
        .ok_or(Error::BudgetExceeded)
}
#[cfg(unix)]
fn available_memory() -> Result<usize> {
    let mut text = String::new();
    std::fs::File::open("/proc/meminfo")
        .map_err(|_| Error::BudgetExceeded)?
        .take(65537)
        .read_to_string(&mut text)
        .map_err(|_| Error::BudgetExceeded)?;
    if text.len() > 65536 {
        return Err(Error::BudgetExceeded);
    }
    let mut available = None;
    for line in text.lines() {
        let mut p = line.split_ascii_whitespace();
        if p.next() != Some("MemAvailable:") {
            continue;
        }
        if available.is_some() {
            return Err(Error::BudgetExceeded);
        }
        let number = p
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .ok_or(Error::BudgetExceeded)?;
        if p.next() != Some("kB") || p.next().is_some() {
            return Err(Error::BudgetExceeded);
        }
        available = Some(number.checked_mul(1024).ok_or(Error::BudgetExceeded)?);
    }
    available.filter(|n| *n > 0).ok_or(Error::BudgetExceeded)
}
fn metadata(ring: usize, threads: usize) -> Result<usize> {
    MAX_JOBS
        .checked_mul(
            size_of::<OriginalStagerJob>() + size_of::<abi::CopyJob>() + 2 * size_of::<AtomicU8>(),
        )
        .and_then(|n| {
            n.checked_add(
                512 * (2 * size_of::<usize>() + size_of::<AtomicBool>())
                    + size_of::<stream_all::EventBank>()
                    + 2 * size_of::<usize>()
                    + ring * (size_of::<Slot>() + size_of::<abi::WorkerSlot>())
                    + 144 * size_of::<ResidentExpertBankMember>()
                    + threads * size_of::<JoinHandle<()>>()
                    + 256 * size_of::<DeviceBuffer<'_>>()
                    + size_of::<Flight<'_>>()
                    + size_of::<Shared>()
                    + size_of::<OriginalExpertStager<'_>>()
                    + 65537
                    + 256,
            )
        })
        .filter(|n| *n <= META_CAP)
        .ok_or(Error::BudgetExceeded)
}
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
    fn open_original_stager(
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
impl<'ctx> OriginalExpertStager<'ctx> {
    pub fn host_charge_bytes(&self) -> usize {
        self.host_bytes
    }
    pub fn metadata_bytes(&self) -> usize {
        self.metadata_bytes
    }
    pub fn ring(&self) -> usize {
        self.slots.len()
    }
    pub fn pinned_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.buffer.pinned()).count()
    }
    pub fn is_failed(&self) -> bool {
        self.context.is_poisoned() || self.shared.failed.load(Ordering::Acquire) || self.closed
    }
    /// The destination and stream owners move into the actor. Forgetting the
    /// pending loan leaves these actual resources live and prevents another start.
    pub fn start<'batch>(
        &'batch mut self,
        jobs: Vec<OriginalStagerJob>,
        destinations: Vec<DeviceBuffer<'ctx>>,
        stream: OriginalGpuStream<'ctx>,
    ) -> Result<OriginalStagerBatch<'batch, 'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if self.external
            || self.flight.is_some()
            || jobs.is_empty()
            || jobs.len() > MAX_JOBS
            || jobs.capacity() > MAX_JOBS
            || destinations.is_empty()
            || destinations.len() > 256
            || destinations.capacity() > 256
        {
            return Err(Error::InvalidSize);
        }
        stream.validate_context(self.context)?;
        for buffer in &destinations {
            if !std::ptr::eq(buffer.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            buffer
                .handle
                .ok_or(Error::ContextPoisoned)?
                .validate_extent(buffer.bytes)?;
        }
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        // All genuine span/whole-source geometry is admitted before any worker write.
        for job in &jobs {
            source.job(job, self.blob_bytes)?;
        }
        {
            let mut work = self
                .shared
                .work
                .lock()
                .map_err(|_| Error::ContextPoisoned)?;
            work.jobs.clear();
            for job in &jobs {
                work.jobs.push(source.job(job, self.blob_bytes)?);
            }
            for ready in self.shared.ready.iter().take(jobs.len()) {
                ready.store(0, Ordering::Relaxed);
            }
            let n = jobs.len();
            self.flight = Some(Flight {
                jobs,
                destinations,
                stream,
                next: 0,
                drained: false,
            });
            self.generation = generation;
            self.shared.issued.store(0, Ordering::Release);
            self.shared.head.store(
                (u64::from(generation) << 32) | ((n as u64) << 16),
                Ordering::Release,
            );
            // Publication under the same predicate mutex prevents a late old-generation
            // worker seeing generation before its head/actual retained job owners exist.
            work.generation = generation;
        }
        self.shared.cv.notify_all();
        Ok(OriginalStagerBatch {
            stager: self,
            finished: false,
        })
    }
    fn drain(&mut self) -> Result<()> {
        self.shared.stop(self.generation);
        let workers = if self.shared.failed.load(Ordering::Acquire) {
            Err(self.shared.error())
        } else {
            Ok(())
        };
        let dma = self.flight.as_mut().map_or(Ok(()), |flight| {
            if flight.drained {
                return Ok(());
            }
            let r = flight.stream.synchronize();
            if r.is_ok() {
                flight.drained = true;
            }
            r
        });
        let result = combine(workers, dma);
        if result.is_err() {
            self.shared.failed.store(true, Ordering::Release);
            self.context.poison();
            self.context.retain_driver();
        }
        result
    }
    fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let mut result = self.drain();
        if let Ok(mut work) = self.shared.work.lock() {
            work.quit = true;
        } else {
            result = combine(result, Err(Error::ContextPoisoned));
        }
        self.shared.cv.notify_all();
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                result = combine(
                    result,
                    Err(Error::InvalidDriverValue("Original Stager join")),
                );
            }
        }
        if self.shared.failed.load(Ordering::Acquire) {
            result = combine(result, Err(self.shared.error()));
        }
        if result.is_err() || self.context.is_poisoned() {
            self.context.poison();
            self.context.retain_driver();
            if let Some(events) = self.stream_events.take() {
                std::mem::forget(events);
            }
            if let Some(source) = self.source.take() {
                std::mem::forget(source);
            }
            if let Some(flight) = self.flight.take() {
                std::mem::forget(flight);
            }
            std::mem::forget(std::mem::take(&mut self.slots));
            std::mem::forget(self.api.clone());
            self.closed = true;
            return combine(result, Err(Error::ContextPoisoned));
        }
        let cleanup = (|| {
            let guard = self.context.enter()?;
            let mut op = Ok(());
            if let Some(events) = self.stream_events.as_ref() {
                op = combine(op, events.retire(&self.api));
            }
            for slot in &mut self.slots {
                op = combine(op, self.api.event_sync(slot.event));
            }
            if op.is_ok() {
                for slot in &mut self.slots {
                    op = combine(op, self.api.event_destroy(slot.event));
                    op = combine(op, self.api.free_buffer(&mut slot.buffer));
                }
            }
            combine(op, guard.finish())
        })();
        if cleanup.is_err() {
            self.context.poison();
            self.context.retain_driver();
            if let Some(events) = self.stream_events.take() {
                std::mem::forget(events);
            }
            if let Some(source) = self.source.take() {
                std::mem::forget(source);
            }
            if let Some(flight) = self.flight.take() {
                std::mem::forget(flight);
            }
            std::mem::forget(std::mem::take(&mut self.slots));
            std::mem::forget(self.api.clone());
        } else {
            self.stream_events.take();
            self.source.take();
            self.flight.take();
        }
        self.closed = true;
        cleanup
    }
    /// Recover actual owners after a dropped, successfully drained batch. There
    /// is no caller completion bit and no second drain/copy on this path.
    pub fn take_completed(&mut self) -> Result<Option<OriginalStagerCompleted<'ctx>>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if self.flight.as_ref().is_some_and(|f| !f.drained) {
            return Err(Error::InvalidSize);
        }
        Ok(self.flight.take().map(|f| OriginalStagerCompleted {
            destinations: f.destinations,
            stream: f.stream,
        }))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
impl Drop for OriginalExpertStager<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub struct OriginalStagerBatch<'batch, 'ctx> {
    stager: &'batch mut OriginalExpertStager<'ctx>,
    finished: bool,
}
impl<'ctx> OriginalStagerBatch<'_, 'ctx> {
    pub fn len(&self) -> usize {
        self.stager.flight.as_ref().map_or(0, |f| f.jobs.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Ascending job publication exactly Original wait(j)/issued_one(j). The
    /// actual ring may copy ahead; no host completion is inferred from ready.
    pub fn issue(&mut self, job: usize, destination: usize, offset: usize) -> Result<()> {
        if self.stager.is_failed() {
            return Err(self.stager.shared.error());
        }
        let flight = self.stager.flight.as_ref().ok_or(Error::InvalidSize)?;
        if job != flight.next || job >= flight.jobs.len() {
            return Err(Error::InvalidSize);
        }
        let buffer = flight
            .destinations
            .get(destination)
            .ok_or(Error::InvalidSize)?;
        let raw = self
            .stager
            .source
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .job(&flight.jobs[job], self.stager.blob_bytes)?;
        let target = buffer
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(buffer.bytes, offset, raw.bytes())?;
        while self.stager.shared.ready[job].load(Ordering::Acquire) == 0 {
            if self.stager.shared.failed.load(Ordering::Acquire) {
                return Err(self.stager.shared.error());
            }
            thread::yield_now();
        }
        let slot = job % self.stager.slots.len();
        let host = &self.stager.slots[slot].buffer;
        let event = self.stager.slots[slot].event;
        let api = &self.stager.api;
        let flight = self.stager.flight.as_mut().ok_or(Error::InvalidSize)?;
        let result = flight
            .stream
            .with_enqueue(|stream| api.issue(target, host, raw.bytes(), stream, event));
        if result.is_err() {
            self.stager.shared.failed.store(true, Ordering::Release);
            self.stager.context.poison();
            self.stager.context.retain_driver();
            return result;
        }
        self.stager.shared.issued.store(job + 1, Ordering::Release);
        flight.next += 1;
        Ok(())
    }
    /// Only real destination objects can be consumed by closed GPU producers.
    /// This is addressability, not a finite or copy-completion certificate. The
    /// caller must install its genuine copied/used event ordering independently.
    pub fn with_destinations<T>(
        &self,
        callback: impl FnOnce(&[DeviceBuffer<'ctx>]) -> Result<T>,
    ) -> Result<T> {
        if self.stager.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        callback(
            &self
                .stager
                .flight
                .as_ref()
                .ok_or(Error::InvalidSize)?
                .destinations,
        )
    }
    pub fn finish(mut self) -> Result<OriginalStagerCompleted<'ctx>> {
        self.stager.drain()?;
        let flight = self.stager.flight.take().ok_or(Error::InvalidSize)?;
        self.finished = true;
        Ok(OriginalStagerCompleted {
            destinations: flight.destinations,
            stream: flight.stream,
        })
    }
}
impl Drop for OriginalStagerBatch<'_, '_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.stager.drain();
        }
    }
}
/// Actual worker quiescence + stream completion observed. Still no model/finite
/// authority; old numeric/source/current-txn checks remain with the consumer.
pub struct OriginalStagerCompleted<'ctx> {
    destinations: Vec<DeviceBuffer<'ctx>>,
    stream: OriginalGpuStream<'ctx>,
}
impl<'ctx> OriginalStagerCompleted<'ctx> {
    pub fn into_parts(self) -> (Vec<DeviceBuffer<'ctx>>, OriginalGpuStream<'ctx>) {
        (self.destinations, self.stream)
    }
}

#[path = "original_stream_all.rs"]
mod stream_all;
pub use stream_all::{
    OriginalStreamAll, OriginalStreamAllCompleted, OriginalStreamAllForward,
    OriginalStreamAllOptions,
};
pub(crate) use stream_all::{
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember,
};

/// Source-owned actual contiguous G/U/D assembly, never a finite/pinned or
/// current-row certificate. The source FD and genuine Context remain retained
/// alongside initialized host storage until the closed cache fill drains.
pub struct OriginalFileExpertBlob<'ctx> {
    context: &'ctx Context<'ctx>,
    source: std::rc::Rc<FileExpertSourceLease>,
    layer: u8,
    expert: u32,
    bytes: Box<[u8]>,
}
impl OriginalFileExpertBlob<'_> {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn layer(&self) -> u8 {
        self.layer
    }
    pub fn expert(&self) -> u32 {
        self.expert
    }
    pub fn source_digest(&self) -> [u8; 32] {
        self.source.digest()
    }
    pub fn retained_metadata_bytes(&self) -> usize {
        size_of::<Self>() + 2 * size_of::<usize>()
    }
    pub(crate) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        self.source
            .validate_current()
            .map_err(|_| Error::InvalidSize)?;
        let total = [
            LayerRole::FfnGateExperts,
            LayerRole::FfnUpExperts,
            LayerRole::FfnDownExperts,
        ]
        .into_iter()
        .try_fold(0usize, |n, r| {
            n.checked_add(
                self.source
                    .member(self.layer, r)
                    .map_err(|_| Error::InvalidSize)?
                    .expert_bytes(),
            )
            .ok_or(Error::InvalidSize)
        })?;
        if self.expert >= 512 || self.bytes.len() != total {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
}
impl<'ctx> OriginalExpertStager<'ctx> {
    pub fn retained_file_source(&self) -> Result<&FileExpertSourceLease> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        let file = source.file.as_ref().ok_or(Error::InvalidQwenShape)?;
        file.lease
            .validate_current()
            .map_err(|_| Error::InvalidSize)?;
        Ok(file.lease.as_ref())
    }
    pub fn file_blob(
        &self,
        layer: u8,
        expert: u32,
        host_allowance: usize,
    ) -> Result<OriginalFileExpertBlob<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        let file = source.file.as_ref().ok_or(Error::InvalidQwenShape)?;
        file.lease
            .validate_current()
            .map_err(|_| Error::InvalidSize)?;
        let raw = source.raw_at(layer, expert, self.blob_bytes)?;
        let charge = raw
            .bytes()
            .checked_add(size_of::<OriginalFileExpertBlob<'_>>() + 2 * size_of::<usize>())
            .ok_or(Error::BudgetExceeded)?;
        if source
            .charge()
            .checked_add(self.host_bytes as u64)
            .and_then(|n| n.checked_add(charge as u64))
            .is_none_or(|n| n > SOURCE_CAP)
            || charge > host_allowance
            || available_memory()? < charge.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
        {
            return Err(Error::BudgetExceeded);
        }
        let bytes = raw.owned_blob()?;
        file.lease
            .validate_current()
            .map_err(|_| Error::InvalidSize)?;
        let blob = OriginalFileExpertBlob {
            context: self.context,
            source: std::rc::Rc::clone(&file.lease),
            layer,
            expert,
            bytes,
        };
        blob.validate_context(self.context)?;
        Ok(blob)
    }
}

impl OriginalExpertStager<'_> {
    /// Only this actual transient source can mint its jobs; arbitrary caller
    /// layer/expert values are bounded selectors, not a source capability.
    pub fn file_job(&self, layer: u8, expert: u32) -> Result<OriginalStagerJob> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        let file = source.file.as_ref().ok_or(Error::InvalidQwenShape)?;
        file.lease
            .validate_current()
            .map_err(|_| Error::InvalidSize)?;
        source.raw_at(layer, expert, self.blob_bytes)?;
        Ok(OriginalStagerJob {
            spans: None,
            file: Some((layer, expert)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `stop` is the fence after which the caller releases the sources the workers copy from. A worker that claimed
    /// before it must have left (`active == 0`) when it returns; a claim that completes AFTER it returned would copy
    /// from released memory. The window is a few nanoseconds (store-buffering on `head`/`active`), so this is a
    /// statistical guard: helpers run the real claim prologue and, once `stop` returned, a flag marks the source released.
    #[test]
    fn stop_leaves_no_worker_claiming_after_it_returns() {
        let shared = Arc::new(Shared {
            work: Mutex::new(Work { generation: 0, quit: false, jobs: Vec::new() }),
            cv: Condvar::new(),
            head: AtomicU64::new(0),
            issued: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            ready: Vec::new(),
            started: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            slots: Vec::new(),
        });
        let released = Arc::new(AtomicBool::new(false));
        let late = Arc::new(AtomicUsize::new(0));
        let quit = Arc::new(AtomicBool::new(false));
        let round = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let helpers: Vec<_> = (0..6)
            .map(|_| {
                let (shared, released, late, quit, round) =
                    (shared.clone(), released.clone(), late.clone(), quit.clone(), round.clone());
                thread::spawn(move || {
                    while !quit.load(Ordering::Acquire) {
                        let generation = round.load(Ordering::Acquire);
                        if let Some((active, _job)) = shared.enter_claim(generation) {
                            // the "copy from the source", then a check that the source was not released meanwhile
                            for _ in 0..200 {
                                std::hint::spin_loop();
                            }
                            if released.load(Ordering::SeqCst) {
                                late.fetch_add(1, Ordering::SeqCst);
                            }
                            drop(active);
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                })
            })
            .collect();
        for generation in 1..=100_000u32 {
            round.store(generation, Ordering::Release);
            shared.head.store((u64::from(generation) << 32) | (4000 << 16), Ordering::Release);
            for _ in 0..20 {
                std::hint::spin_loop();
            }
            shared.stop(generation);
            released.store(true, Ordering::SeqCst);
            for _ in 0..400 {
                std::hint::spin_loop();
            }
            released.store(false, Ordering::SeqCst);
        }
        quit.store(true, Ordering::Release);
        for helper in helpers {
            helper.join().unwrap();
        }
        assert_eq!(late.load(Ordering::SeqCst), 0, "a worker claimed after stop returned");
    }
}
