//! `Shared` state of the expert stager and its worker threads: claiming and failing jobs, the worker loop, generation
//! and ring-slot waits, and the host memory probe.
//! Apart from `original_expert_stager_lifecycle`, which is the owner side.

use super::{
    Active, Arc, AtomicBool, AtomicU8, DeviceBuffer, Error, Flight, JoinHandle, MAX_EXPERTS, MAX_JOBS, MAX_LAYERS,
    META_CAP, Ordering,
    OriginalExpertStager, OriginalStagerJob, ResidentExpertBankMember, Result, Shared, Slot, abi, size_of,
    stream_all, thread,
};
#[cfg(unix)]
use super::Read;

impl Shared {
    pub(super) fn fail(&self, error: Error) {
        self.failed.store(true, Ordering::Release);
        if let Ok(mut first) = self.error.lock() {
            if first.is_none() {
                *first = Some(error);
            }
        }
        self.cv.notify_all();
    }
    pub(super) fn error(&self) -> Error {
        self.error.lock().ok().and_then(|mut e| e.take()).unwrap_or(Error::ContextPoisoned)
    }
    pub(super) fn claim(&self, generation: u32) -> Option<usize> {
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
            match self.head.compare_exchange_weak(cur, cur + 1, Ordering::SeqCst, Ordering::Acquire) {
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
    pub(super) fn enter_claim(&self, generation: u32) -> Option<(Active<'_>, usize)> {
        self.active.fetch_add(1, Ordering::SeqCst);
        let active = Active(self);
        let j = self.claim(generation)?; // no claim: `active` drops here
        Some((active, j))
    }
    pub(super) fn stop(&self, generation: u32) {
        self.head.store(u64::from(generation) << 32, Ordering::SeqCst);
        self.issued.store(1 << 30, Ordering::Release);
        while self.active.load(Ordering::SeqCst) != 0 {
            thread::yield_now();
        }
    }
}
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::AcqRel);
    }
}
pub(super) fn worker(api: Arc<abi::Api>, shared: Arc<Shared>, context: usize) {
    if let Err(error) = api.worker_enter(context) {
        shared.fail(error);
        return;
    }
    shared.started.fetch_add(1, Ordering::Release);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker_loop(&api, &shared)));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => shared.fail(error),
        Err(_) => shared.fail(Error::InvalidDriverValue("Original Stager worker panic")),
    }
    if let Err(error) = api.worker_leave(context) {
        shared.fail(error);
    }
}
fn worker_loop(api: &abi::Api, shared: &Shared) -> Result<()> {
    let mut seen = 0;
    loop {
        if !wait_generation(shared, &mut seen)? {
            return Ok(());
        }
        drain_claims(api, shared, seen)?;
    }
}
/// Blocks until a new generation is published; false when the worker must quit.
fn wait_generation(shared: &Shared, seen: &mut u32) -> Result<bool> {
    let mut work = shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
    while !work.quit && !shared.failed.load(Ordering::Acquire) && work.generation == *seen {
        work = shared.cv.wait(work).map_err(|_| Error::ContextPoisoned)?;
    }
    if work.quit || shared.failed.load(Ordering::Acquire) {
        return Ok(false);
    }
    *seen = work.generation;
    Ok(true)
}
/// Copies every job of generation `seen` this worker can claim.
fn drain_claims(api: &abi::Api, shared: &Shared, seen: u32) -> Result<()> {
    loop {
        // Active precedes the generation CAS, exactly Original finish's fence.
        let Some((active, j)) = shared.enter_claim(seen) else {
            return Ok(());
        };
        if shared.failed.load(Ordering::Acquire) {
            return Err(Error::ContextPoisoned);
        }
        let slot = shared.slots[j % shared.slots.len()];
        if j >= shared.slots.len() {
            wait_ring_slot(api, shared, j, slot.event)?;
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
/// Job `j` reuses a ring slot: wait for the job that last used it to be issued, then for its event.
fn wait_ring_slot(api: &abi::Api, shared: &Shared, j: usize, event: usize) -> Result<()> {
    while shared.issued.load(Ordering::Acquire) <= j - shared.slots.len() {
        if shared.failed.load(Ordering::Acquire) {
            return Err(Error::ContextPoisoned);
        }
        thread::yield_now();
    }
    if shared.failed.load(Ordering::Acquire) {
        return Err(Error::ContextPoisoned);
    }
    api.event_sync(event)
}
#[cfg(windows)]
pub(super) fn available_memory() -> Result<usize> {
    libc::physical_memory()
        .and_then(|(_, available)| usize::try_from(available).ok())
        .filter(|n| *n > 0)
        .ok_or(Error::BudgetExceeded)
}
#[cfg(unix)]
fn read_meminfo() -> Result<String> {
    let mut text = String::new();
    std::fs::File::open("/proc/meminfo")
        .map_err(|_| Error::BudgetExceeded)?
        .take(65537)
        .read_to_string(&mut text)
        .map_err(|_| Error::BudgetExceeded)?;
    if text.len() > 65536 {
        return Err(Error::BudgetExceeded);
    }
    Ok(text)
}
#[cfg(unix)]
pub(super) fn available_memory() -> Result<usize> {
    let text = read_meminfo()?;
    let mut available = None;
    for line in text.lines() {
        let mut p = line.split_ascii_whitespace();
        if p.next() != Some("MemAvailable:") {
            continue;
        }
        if available.is_some() {
            return Err(Error::BudgetExceeded);
        }
        available = Some(mem_available_bytes(p)?);
    }
    available.filter(|n| *n > 0).ok_or(Error::BudgetExceeded)
}
/// The `MemAvailable:` value in bytes, from the fields after the label (`<number> kB` and nothing else).
#[cfg(unix)]
fn mem_available_bytes(mut p: std::str::SplitAsciiWhitespace<'_>) -> Result<usize> {
    let number = p.next().and_then(|n| n.parse::<usize>().ok()).ok_or(Error::BudgetExceeded)?;
    if p.next() != Some("kB") || p.next().is_some() {
        return Err(Error::BudgetExceeded);
    }
    number.checked_mul(1024).ok_or(Error::BudgetExceeded)
}
pub(super) fn metadata(ring: usize, threads: usize) -> Result<usize> {
    MAX_JOBS
        .checked_mul(size_of::<OriginalStagerJob>() + size_of::<abi::CopyJob>() + 2 * size_of::<AtomicU8>())
        .and_then(|n| {
            n.checked_add(
                MAX_EXPERTS as usize * (2 * size_of::<usize>() + size_of::<AtomicBool>())
                    + size_of::<stream_all::EventBank>()
                    + 2 * size_of::<usize>()
                    + ring * (size_of::<Slot>() + size_of::<abi::WorkerSlot>())
                    + 3 * MAX_LAYERS as usize * size_of::<ResidentExpertBankMember>()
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
