//! Moved out of the parent module by STRA-338: impl OriginalExpertStager.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalExpertStager<'ctx> {
    /// Scope guarantees join/drain even on panic. No callback can extract the
    /// physical parent owner or issuer addresses; source-current/finite/actual
    /// runtime row checks remain mandatory at the caller's producer boundary.
    pub fn run_stream_all<'arena, 'loan, T>(
        &mut self,
        rows: OriginalPromptRows<'arena, 'loan, 'ctx>,
        copy: OriginalGpuStream<'ctx>,
        compute: OriginalGpuStream<'ctx>,
        first: u8,
        end: u8,
        options: OriginalStreamAllOptions,
        host_allowance: usize,
        consumer: impl FnOnce(&mut OriginalStreamAll<'_, 'arena, 'loan, 'ctx>) -> Result<T>,
    ) -> Result<(T, OriginalStreamAllCompleted<'arena, 'loan, 'ctx>)> {
        if self.is_failed() || self.external || self.flight.is_some() {
            return Err(Error::ContextPoisoned);
        }
        if first >= end || end > 48 {
            return Err(Error::InvalidQwenShape);
        }
        if !std::ptr::eq(rows.context(), self.context) {
            return Err(Error::ContextMismatch);
        }
        copy.validate_context(self.context)?;
        compute.validate_context(self.context)?;
        let ring = rows.copy_ring_slots()?;
        if !options.eligible(rows.rows(), ring) {
            return Err(Error::InvalidQwenShape);
        }
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        source.validate()?;
        let metadata_bytes = MAX_JOBS
            .checked_mul(size_of::<Entry>())
            .and_then(|n| {
                n.checked_add(
                    GPU_RING_MAX * size_of::<BufferHandle>()
                        + size_of::<Issuer>()
                        + size_of::<OriginalStreamAll<'_, '_, '_, '_>>()
                        + size_of::<JoinHandle<()>>(),
                )
            })
            .filter(|n| *n <= META_CAP)
            .ok_or(Error::BudgetExceeded)?;
        if self.metadata_bytes.checked_add(metadata_bytes).is_none_or(|n| n > META_CAP) {
            return Err(Error::BudgetExceeded);
        }
        let extra =
            metadata_bytes.checked_add(if options.issuer { WORKER_STACK } else { 0 }).ok_or(Error::BudgetExceeded)?;
        if extra > host_allowance
            || available_memory()? < extra.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
            || source
                .charge()
                .checked_add(self.host_bytes as u64)
                .and_then(|n| n.checked_add(extra as u64))
                .is_none_or(|n| n > SOURCE_CAP)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut entries = Vec::new();
        let mut targets = Vec::new();
        let mut copied = Vec::new();
        let mut used = Vec::new();
        entries.try_reserve_exact(MAX_JOBS).map_err(|_| Error::HostAllocation)?;
        targets.try_reserve_exact(GPU_RING_MAX).map_err(|_| Error::HostAllocation)?;
        if entries.capacity() > MAX_JOBS || targets.capacity() > GPU_RING_MAX {
            return Err(Error::BudgetExceeded);
        }
        for s in 0..ring {
            let (h, n) = rows.copy_ring_span(s)?;
            h.validate_extent(n)?;
            if n < self.blob_bytes {
                return Err(Error::InvalidSize);
            }
            targets.push(h);
        }
        let mut layer_start = [0usize; 49];
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        {
            let mut work = self.shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
            work.jobs.clear();
            for l in first..end {
                layer_start[l as usize] = entries.len();
                for e in 0..512u32 {
                    if rows.cache_expert_span(l as usize, e as usize)?.is_some() {
                        continue;
                    }
                    let raw = source.raw_at(l, e, self.blob_bytes)?;
                    let job = work.jobs.len();
                    entries.push(Entry { layer: l, expert: e, bytes: raw.bytes(), job });
                    work.jobs.push(raw);
                }
            }
            for l in end..=48 {
                layer_start[l as usize] = entries.len();
            }
        }
        // Persistent Original RING_MAX copied/used bank. Constructor metadata
        // reserves it; same real events/stage_live survive subsequent prompt chunks.
        if self.stream_events.is_none() {
            copied.try_reserve_exact(GPU_RING_MAX).map_err(|_| Error::HostAllocation)?;
            used.try_reserve_exact(GPU_RING_MAX).map_err(|_| Error::HostAllocation)?;
            if copied.capacity() > GPU_RING_MAX || used.capacity() > GPU_RING_MAX {
                return Err(Error::BudgetExceeded);
            }
            let mut live = Vec::new();
            live.try_reserve_exact(GPU_RING_MAX).map_err(|_| Error::HostAllocation)?;
            if live.capacity() > GPU_RING_MAX {
                return Err(Error::BudgetExceeded);
            }
            live.resize_with(GPU_RING_MAX, || AtomicBool::new(false));
            let guard = self.context.enter().inspect_err(|_| {
                self.context.poison();
                self.context.retain_driver();
            })?;
            let creation: Result<()> = (|| {
                for _ in 0..GPU_RING_MAX {
                    copied.push(self.api.event_create()?);
                    used.push(self.api.event_create()?);
                }
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            if let Err(primary) = combine(creation, pop) {
                if self.context.is_poisoned() {
                    std::mem::forget(copied);
                    std::mem::forget(used);
                    std::mem::forget(self.api.clone());
                    return Err(primary);
                }
                let cleanup = (|| {
                    let guard = self.context.enter()?;
                    let mut r = Ok(());
                    for e in copied.iter().chain(&used) {
                        r = combine(r, self.api.event_destroy(*e));
                    }
                    combine(r, guard.finish())
                })();
                if cleanup.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                    std::mem::forget(copied);
                    std::mem::forget(used);
                    std::mem::forget(self.api.clone());
                }
                return combine(Err(primary), cleanup);
            }
            self.stream_events = Some(Arc::new(EventBank { copied, used, live }));
        }
        let events = self.stream_events.as_ref().ok_or(Error::ContextPoisoned)?.clone();
        let issuer = Arc::new(Issuer {
            entries,
            targets,
            events,
            issued: AtomicUsize::new(0),
            consumed: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            ring,
        });
        let mut scope = OriginalStreamAll {
            stager: self,
            rows: Some(rows),
            copy: Some(copy),
            compute: Some(compute),
            issuer,
            thread: None,
            layer_start,
            first,
            end,
            next_layer: first,
            cursor: layer_start[first as usize],
            finished: false,
        };
        {
            let mut work = scope.stager.shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
            for ready in scope.stager.shared.ready.iter().take(work.jobs.len()) {
                ready.store(0, Ordering::Relaxed);
            }
            scope.stager.external = true;
            scope.stager.generation = generation;
            scope.stager.shared.issued.store(0, Ordering::Release);
            scope
                .stager
                .shared
                .head
                .store((u64::from(generation) << 32) | ((work.jobs.len() as u64) << 16), Ordering::Release);
            work.generation = generation;
        }
        scope.stager.shared.cv.notify_all();
        let start = if options.issuer {
            let api = scope.stager.api.clone();
            let shared = scope.issuer.clone();
            let stager = scope.stager.shared.clone();
            let token = abi::Api::context_token(scope.stager.context.handle.ok_or(Error::ContextPoisoned)?);
            let stream = scope.copy.as_mut().ok_or(Error::InvalidSize)?.with_enqueue(Ok)?;
            match thread::Builder::new()
                .stack_size(WORKER_STACK)
                .spawn(move || issuer_thread(api, shared, stager, token, stream))
            {
                Ok(t) => {
                    scope.thread = Some(t);
                    Ok(())
                }
                Err(_) => Err(Error::HostAllocation),
            }
        } else {
            scope.issue_inline(ring)
        };
        if let Err(primary) = start {
            return combine(Err(primary), scope.cleanup());
        }
        let invoked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| consumer(&mut scope)));
        let result = match invoked {
            Ok(result) => result,
            Err(panic) => {
                let _ = scope.cleanup();
                std::panic::resume_unwind(panic)
            }
        };
        let complete = if result.is_ok() && (scope.next_layer != end || scope.cursor != scope.issuer.entries.len()) {
            Err(Error::InvalidQwenShape)
        } else {
            Ok(())
        };
        let result = combine(result, complete);
        let cleanup = scope.cleanup();
        let value = combine(result, cleanup)?;
        let completed = OriginalStreamAllCompleted {
            rows: scope.rows.take().ok_or(Error::ContextPoisoned)?,
            copy: scope.copy.take().ok_or(Error::ContextPoisoned)?,
            compute: scope.compute.take().ok_or(Error::ContextPoisoned)?,
            streamed: scope.issuer.issued.load(Ordering::Acquire),
        };
        Ok((value, completed))
    }
}
