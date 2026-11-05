//! Moved out of the parent module by STRA-338: impl OriginalFileExpertSource (4).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalFileExpertSource<'ctx> {
    pub(in super::super) fn prefetch_impl(&mut self, l: usize, experts: &[i64]) -> Result<()> {
        self.live()?;
        if l >= LAYERS || experts.is_empty() {
            return Ok(());
        }
        let mut todo = Vec::new();
        todo.try_reserve_exact(experts.len().min(N))
            .map_err(|_| Error::HostAllocation)?;
        for &e in experts {
            if e < 0 || e >= EXPERTS as i64 {
                continue;
            }
            let k = l * EXPERTS + e as usize;
            if self.has_resident(l, e as usize)
                || self.overrides.get(k).copied().unwrap_or(NONE) != NONE
            {
                continue;
            }
            let (v, fill) = self.claim_stage(k)?;
            if fill {
                todo.push((v, k));
                let stamp = self.warm_stamp[k];
                if stamp != 0 && (stamp as u64).wrapping_add(3) >= self.epoch.wrapping_add(1) {
                    let mut c = self.counts.get();
                    c.warm_hits = c.warm_hits.wrapping_add(1);
                    self.counts.set(c);
                }
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(todo.len())
            .map_err(|_| Error::HostAllocation)?;
        for &(v, k) in &todo {
            let raw = self
                .parts(l, k % EXPERTS)?
                .map(|p| (p.as_ptr() as usize, p.len()));
            jobs.push(abi::copy_parts_record(raw, &mut self.stage[v].data)?);
        }
        let next = AtomicUsize::new(0);
        let mut result: Vec<Mutex<Option<(Result<()>, u64)>>> = Vec::new();
        result
            .try_reserve_exact(todo.len())
            .map_err(|_| Error::HostAllocation)?;
        result.resize_with(todo.len(), || Mutex::new(None));
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= jobs.len() {
                break;
            }
            let t = Instant::now();
            let r = jobs[i].run();
            if let Ok(mut out) = result[i].lock() {
                *out = Some((r, t.elapsed().as_micros() as u64));
            }
        };
        let nt = jobs.len().min(self.fetch_threads);
        let stack = abi::worker_stack_bytes()?;
        self.admit_extra(
            nt.saturating_sub(1)
                .checked_mul(stack)
                .ok_or(Error::BudgetExceeded)?,
        )?;
        let spawned = thread::scope(|s| {
            let mut workers = Vec::new();
            workers
                .try_reserve_exact(nt.saturating_sub(1))
                .map_err(|_| Error::HostAllocation)?;
            for _ in 1..nt {
                workers.push(
                    thread::Builder::new()
                        .stack_size(stack)
                        .spawn_scoped(s, work)
                        .map_err(|_| Error::HostAllocation)?,
                );
            }
            work();
            for w in workers {
                if w.join().is_err() {
                    return Err(Error::HostAllocation);
                }
            }
            Ok(())
        });
        let source = self
            .lease
            .validate_current()
            .map_err(|_| Error::InvalidSize);
        let mut first = None;
        for (i, &(v, k)) in todo.iter().enumerate() {
            let completed = result[i].lock().ok().and_then(|mut r| r.take());
            let ok = completed.as_ref().is_some_and(|(r, _)| r.is_ok()) && source.is_ok();
            let mut c = self.counts.get();
            if let Some((r, us)) = completed {
                c.file_us = c.file_us.wrapping_add(us);
                if r.is_ok() && source.is_ok() {
                    c.file_read_bytes = c.file_read_bytes.wrapping_add(self.layer_bytes[l] as u64);
                    c.file_blob_bytes = c.file_blob_bytes.wrapping_add(self.layer_bytes[l] as u64);
                } else if first.is_none() {
                    first = r.err().or(Some(Error::InvalidSize));
                }
            } else if first.is_none() {
                first = Some(Error::HostAllocation);
            }
            self.counts.set(c);
            self.stage[v].busy = false;
            if !ok {
                self.stage_of.remove(&k);
                self.stage[v].key = NONE;
            }
        }
        combine(combine(spawned, source), first.map_or(Ok(()), Err))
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
        let operation = (|| {
            self.context.synchronize()?;
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            let x = self.exchange.as_mut().map_or(Ok(()), |a| api.close(a));
            let a = self.arena.as_mut().map_or(Ok(()), |a| api.close(a));
            combine(x, a)
        })();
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
            std::mem::forget(a);
        }
        if let Some(a) = self.exchange.take() {
            std::mem::forget(a);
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
}
