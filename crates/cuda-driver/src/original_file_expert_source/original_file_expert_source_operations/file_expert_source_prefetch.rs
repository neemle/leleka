//! File expert source prefetch and teardown: claims stages for wanted experts, copies them in parallel worker
//! threads, accounts hits and fetches, and closes or retains the source's arenas and stages.

use super::{
    AtomicUsize, EXPERTS, Error, Instant, Mutex, N, NONE, Ordering, OriginalFileExpertSource, Result, abi, combine,
    thread,
};

impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(in super::super) fn prefetch_impl(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        self.live()?;
        if l >= self.layers || experts.is_empty() {
            return Ok(());
        }
        let todo = self.claim_prefetch(l, experts)?;
        if todo.is_empty() {
            return Ok(());
        }
        let jobs = self.prefetch_jobs(l, &todo)?;
        let (spawned, result) = self.run_prefetch(&jobs)?;
        self.settle_prefetch(l, &todo, spawned, result)
    }
    /// One copy job per claimed stage, reading the expert's three parts into the stage buffer.
    fn prefetch_jobs(&mut self, l: usize, todo: &[(usize, usize)]) -> Result<Vec<abi::Copy>> {
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(todo.len()).map_err(|_| Error::HostAllocation)?;
        for &(v, k) in todo {
            let raw = self.parts(l, k % EXPERTS)?.map(|p| (p.as_ptr() as usize, p.len()));
            jobs.push(abi::copy_parts_record(raw, &mut self.stage[v].data)?);
        }
        Ok(jobs)
    }
    /// Claims a stage for every wanted expert that is neither resident nor overridden; returns (stage, key) to fill.
    fn claim_prefetch(&mut self, l: usize, experts: &[i64]) -> Result<Vec<(usize, usize)>> {
        let mut todo = Vec::new();
        todo.try_reserve_exact(experts.len().min(N)).map_err(|_| Error::HostAllocation)?;
        for &e in experts {
            if e < 0 || e >= self.experts as i64 {
                continue;
            }
            let k = l * EXPERTS + e as usize;
            if self.has_resident(l, e as usize) || self.overrides.get(k).copied().unwrap_or(NONE) != NONE {
                continue;
            }
            let (v, fill) = self.claim_stage(k)?;
            if fill {
                todo.push((v, k));
                self.note_warm_hit(k);
            }
        }
        Ok(todo)
    }
    fn note_warm_hit(&self, k: usize) {
        let stamp = self.warm_stamp[k];
        if stamp != 0 && (stamp as u64).wrapping_add(3) >= self.epoch.wrapping_add(1) {
            let mut c = self.counts.get();
            c.warm_hits = c.warm_hits.wrapping_add(1);
            self.counts.set(c);
        }
    }
    /// Runs the copy jobs on up to `fetch_threads` scoped workers; the per-job outcomes are in the second value.
    fn run_prefetch(&mut self, jobs: &[abi::Copy]) -> Result<(Result<()>, FetchOutcomes)> {
        let mut result: FetchOutcomes = Vec::new();
        result.try_reserve_exact(jobs.len()).map_err(|_| Error::HostAllocation)?;
        result.resize_with(jobs.len(), || Mutex::new(None));
        let nt = jobs.len().min(self.fetch_threads);
        let stack = abi::worker_stack_bytes()?;
        self.admit_extra(nt.saturating_sub(1).checked_mul(stack).ok_or(Error::BudgetExceeded)?)?;
        let spawned = scoped_fetch(jobs, &result, nt, stack);
        Ok((spawned, result))
    }
    /// Publishes each fetched stage (or drops it on failure), counts the bytes and folds the outcomes.
    fn settle_prefetch(
        &mut self,
        l: usize,
        todo: &[(usize, usize)],
        spawned: Result<()>,
        result: FetchOutcomes,
    ) -> Result<()> {
        let source = self.lease.validate_current().map_err(|_| Error::InvalidSize);
        let mut first = None;
        for (i, &(v, k)) in todo.iter().enumerate() {
            let completed = result[i].lock().ok().and_then(|mut r| r.take());
            let ok = completed.as_ref().is_some_and(|(r, _)| r.is_ok()) && source.is_ok();
            self.account_fetch(l, completed, source.is_ok(), &mut first);
            self.stage[v].busy = false;
            if !ok {
                self.stage_of.remove(&k);
                self.stage[v].key = NONE;
            }
        }
        combine(combine(spawned, source), first.map_or(Ok(()), Err))
    }
    fn account_fetch(
        &self,
        l: usize,
        completed: Option<(Result<()>, u64)>,
        source_ok: bool,
        first: &mut Option<Error>,
    ) {
        let mut c = self.counts.get();
        if let Some((r, us)) = completed {
            c.file_us = c.file_us.wrapping_add(us);
            if r.is_ok() && source_ok {
                c.file_read_bytes = c.file_read_bytes.wrapping_add(self.layer_bytes[l] as u64);
                c.file_blob_bytes = c.file_blob_bytes.wrapping_add(self.layer_bytes[l] as u64);
            } else if first.is_none() {
                *first = r.err().or(Some(Error::InvalidSize));
            }
        } else if first.is_none() {
            *first = Some(Error::HostAllocation);
        }
        self.counts.set(c);
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        if self.context.is_poisoned() {
            self.retain();
            return Err(Error::ContextPoisoned);
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.context.poison();
                self.context.retain_driver();
                self.retain();
                return Err(e);
            }
        };
        let operation = self.close_arenas();
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.context.poison();
            self.context.retain_driver();
            self.retain();
        }
        result
    }
    pub(in super::super) fn retain(&mut self) {
        if let Some(a) = self.arena.take() {
            let _ = std::mem::ManuallyDrop::new(a);
        }
        if let Some(a) = self.exchange.take() {
            let _ = std::mem::ManuallyDrop::new(a);
        }
        if let Some(a) = self.api.take() {
            std::mem::forget(a);
        }
        if let Some(m) = self.map.take() {
            std::mem::forget(m);
        }
        std::mem::forget(self.lease.clone());
        let stage = std::mem::take(&mut self.stage);
        std::mem::forget(stage); /* actual uncertain source storage is retained, not just its address */
    }
    fn close_arenas(&mut self) -> Result<()> {
        self.context.synchronize()?;
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let x = self.exchange.as_mut().map_or(Ok(()), |a| api.close(a));
        let a = self.arena.as_mut().map_or(Ok(()), |a| api.close(a));
        combine(x, a)
    }
}

/// Outcome of one prefetch job (result and elapsed microseconds), filled in by a worker.
type FetchOutcome = Mutex<Option<(Result<()>, u64)>>;
/// Per-job outcomes of a prefetch.
type FetchOutcomes = Vec<FetchOutcome>;

/// One prefetch worker: claims jobs until none are left.
fn fetch_worker(jobs: &[abi::Copy], next: &AtomicUsize, result: &[FetchOutcome]) {
    loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= jobs.len() {
            break;
        }
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let t = Instant::now();
        let r = jobs[i].run();
        if let Ok(mut out) = result[i].lock() {
            *out = Some((r, t.elapsed().as_micros() as u64));
        }
    }
}

/// The calling thread plus `nt - 1` scoped workers drain the jobs.
fn scoped_fetch(jobs: &[abi::Copy], result: &[FetchOutcome], nt: usize, stack: usize) -> Result<()> {
    let next = AtomicUsize::new(0);
    let work = || fetch_worker(jobs, &next, result);
    thread::scope(|s| {
        let mut workers = Vec::new();
        workers.try_reserve_exact(nt.saturating_sub(1)).map_err(|_| Error::HostAllocation)?;
        for _ in 1..nt {
            workers.push(
                thread::Builder::new().stack_size(stack).spawn_scoped(s, work).map_err(|_| Error::HostAllocation)?,
            );
        }
        work();
        for w in workers {
            if w.join().is_err() {
                return Err(Error::HostAllocation);
            }
        }
        Ok(())
    })
}
