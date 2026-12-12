//! STRA-338 size: the phases of `OriginalExpertStager::run_stream_all`, extracted in call order.

use super::{
    Arc, AtomicBool, AtomicUsize, BufferHandle, Entry, Error, EventBank, GPU_RING_MAX, HEADROOM, Issuer, JoinHandle,
    LAYER_STARTS, MAX_JOBS, META_CAP, Mutex, Ordering, OriginalExpertStager, OriginalGpuStream, OriginalPromptRows,
    OriginalStreamAll, OriginalStreamAllCompleted, OriginalStreamAllOptions, Result, SOURCE_CAP, WORKER_STACK, abi,
    available_memory, combine, issuer_thread, size_of, thread,
};

/// Persistent Original RING_MAX copied/used bank. Constructor metadata
/// reserves it; same real events/stage_live survive subsequent prompt chunks.
fn reserve_event_bank() -> Result<(Vec<usize>, Vec<usize>, Vec<AtomicBool>)> {
    let mut copied = Vec::new();
    let mut used = Vec::new();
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
    Ok((copied, used, live))
}

/// Bytes of scope bookkeeping: entries, ring handles, issuer, scope and issuer thread handle.
fn stream_metadata_bytes() -> Result<usize> {
    MAX_JOBS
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
        .ok_or(Error::BudgetExceeded)
}

/// Publishes the new generation to the shared job table and wakes the workers.
pub(super) fn arm_scope(scope: &mut OriginalStreamAll<'_, '_, '_, '_>, generation: u32) -> Result<()> {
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
    Ok(())
}

/// The scope over the stager, the genuine rows and both streams, positioned at the first layer.
pub(super) fn open_scope<'s, 'arena, 'loan, 'ctx>(
    stager: &'s mut OriginalExpertStager<'ctx>,
    (rows, copy, compute): (OriginalPromptRows<'arena, 'loan, 'ctx>, OriginalGpuStream<'ctx>, OriginalGpuStream<'ctx>),
    (issuer, layer_start, experts): (Arc<Issuer>, [usize; LAYER_STARTS], usize),
    (first, end): (u8, u8),
) -> OriginalStreamAll<'s, 'arena, 'loan, 'ctx> {
    OriginalStreamAll {
        stager,
        rows: Some(rows),
        copy: Some(copy),
        compute: Some(compute),
        issuer,
        thread: None,
        layer_start,
        experts,
        first,
        end,
        next_layer: first,
        cursor: layer_start[first as usize],
        finished: false,
    }
}

/// Starts the issuer; a start failure cleans the scope up and is returned with the cleanup result.
pub(super) fn start_or_cleanup(
    scope: &mut OriginalStreamAll<'_, '_, '_, '_>,
    options: OriginalStreamAllOptions,
    ring: usize,
) -> Result<()> {
    if let Err(primary) = start_issuer(scope, options, ring)? {
        return combine(Err(primary), scope.cleanup());
    }
    Ok(())
}

/// Starts the issuer thread or issues inline. The outer error returns straight from the caller; the inner one
/// is the start failure the caller cleans up after.
pub(super) fn start_issuer(
    scope: &mut OriginalStreamAll<'_, '_, '_, '_>,
    options: OriginalStreamAllOptions,
    ring: usize,
) -> Result<Result<()>> {
    if !options.issuer {
        return Ok(scope.issue_inline(ring));
    }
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
            Ok(Ok(()))
        }
        Err(_) => Ok(Err(Error::HostAllocation)),
    }
}

/// Runs the consumer (a panic cleans up and resumes), checks every layer was consumed and hands the streams back.
pub(super) fn finish_scope<'arena, 'loan, 'ctx, T>(
    scope: &mut OriginalStreamAll<'_, 'arena, 'loan, 'ctx>,
    end: u8,
    consumer: impl FnOnce(&mut OriginalStreamAll<'_, 'arena, 'loan, 'ctx>) -> Result<T>,
) -> Result<(T, OriginalStreamAllCompleted<'arena, 'loan, 'ctx>)> {
    let invoked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| consumer(&mut *scope)));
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

impl<'ctx> OriginalExpertStager<'ctx> {
    /// Rejects a stager, range, rows or streams that are not usable; returns the copy-ring slot count.
    pub(super) fn stream_preflight(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        streams: (&OriginalGpuStream<'ctx>, &OriginalGpuStream<'ctx>),
        (first, end): (u8, u8),
        options: OriginalStreamAllOptions,
    ) -> Result<usize> {
        if self.is_failed() || self.external || self.flight.is_some() {
            return Err(Error::ContextPoisoned);
        }
        self.pass_experts((first, end))?;
        self.validate_stream_context(rows, streams)?;
        let ring = rows.copy_ring_slots()?;
        if !options.eligible(rows.rows(), ring) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(ring)
    }

    fn validate_stream_context(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        streams: (&OriginalGpuStream<'ctx>, &OriginalGpuStream<'ctx>),
    ) -> Result<()> {
        if !std::ptr::eq(rows.context(), self.context) {
            return Err(Error::ContextMismatch);
        }
        streams.0.validate_context(self.context)?;
        streams.1.validate_context(self.context)
    }

    /// Checks the scope's metadata, issuer stack and source charge against the caps and the host allowance.
    pub(super) fn check_stream_budget(&self, options: OriginalStreamAllOptions, host_allowance: usize) -> Result<()> {
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        source.validate()?;
        let metadata_bytes = stream_metadata_bytes()?;
        if self.metadata_bytes.checked_add(metadata_bytes).is_none_or(|n| n > META_CAP) {
            return Err(Error::BudgetExceeded);
        }
        let extra =
            metadata_bytes.checked_add(if options.issuer { WORKER_STACK } else { 0 }).ok_or(Error::BudgetExceeded)?;
        self.check_stream_extra(source.charge(), extra, host_allowance)
    }

    fn check_stream_extra(&self, charge: u64, extra: usize, host_allowance: usize) -> Result<()> {
        if extra > host_allowance
            || available_memory()? < extra.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
            || self.source_overcharged(charge, extra)
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    fn source_overcharged(&self, charge: u64, extra: usize) -> bool {
        charge
            .checked_add(self.host_bytes as u64)
            .and_then(|n| n.checked_add(extra as u64))
            .is_none_or(|n| n > SOURCE_CAP)
    }

    /// Reserves the entry and target tables and collects the copy-ring target spans.
    pub(super) fn reserve_stream_targets(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        ring: usize,
    ) -> Result<(Vec<Entry>, Vec<BufferHandle>)> {
        let mut entries = Vec::new();
        let mut targets = Vec::new();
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
        Ok((entries, targets))
    }

    /// Queues the source job of every expert the cache does not hold; returns the first entry of each layer.
    pub(super) fn queue_stream_jobs(
        &self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        (first, end): (u8, u8),
        entries: &mut Vec<Entry>,
    ) -> Result<([usize; LAYER_STARTS], usize)> {
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        let experts = self.pass_experts((first, end))?;
        let mut layer_start = [0usize; LAYER_STARTS];
        let mut work = self.shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
        work.jobs.clear();
        for l in first..end {
            layer_start[l as usize] = entries.len();
            for e in 0..experts as u32 {
                if rows.cache_expert_span(l as usize, e as usize)?.is_some() {
                    continue;
                }
                let raw = source.raw_at(l, e, self.blob_bytes)?;
                let job = work.jobs.len();
                entries.push(Entry { layer: l, expert: e, bytes: raw.bytes(), job });
                work.jobs.push(raw);
            }
        }
        for start in &mut layer_start[usize::from(end)..] {
            *start = entries.len();
        }
        Ok((layer_start, experts))
    }

    /// Routed experts of every layer of `first..end`, which the source holds and which agree on that count.
    pub(in super::super) fn pass_experts(&self, (first, end): (u8, u8)) -> Result<usize> {
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        if first >= end || usize::from(end) > source.layers() {
            return Err(Error::InvalidQwenShape);
        }
        let experts = source.experts_of(first);
        let uniform = (first..end).all(|l| source.experts_of(l) == experts);
        if experts == 0 || experts > leleka_model_profile::MAX_EXPERTS as usize || !uniform {
            return Err(Error::InvalidQwenShape);
        }
        Ok(experts)
    }

    pub(super) fn new_issuer(
        &self,
        entries: Vec<Entry>,
        targets: Vec<BufferHandle>,
        ring: usize,
    ) -> Result<Arc<Issuer>> {
        let events = self.stream_events.as_ref().ok_or(Error::ContextPoisoned)?.clone();
        Ok(Arc::new(Issuer {
            entries,
            targets,
            events,
            issued: AtomicUsize::new(0),
            consumed: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            error: Mutex::new(None),
            ring,
        }))
    }

    /// Creates the persistent copied/used event bank on first use.
    pub(super) fn ensure_stream_events(&mut self) -> Result<()> {
        if self.stream_events.is_some() {
            return Ok(());
        }
        let (mut copied, mut used, live) = reserve_event_bank()?;
        let guard = self.context.enter().inspect_err(|_| {
            self.context.poison();
            self.context.retain_driver();
        })?;
        let creation = self.create_events(&mut copied, &mut used);
        let pop = guard.finish();
        if pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        if let Err(primary) = combine(creation, pop) {
            return self.discard_events(copied, used, primary);
        }
        self.stream_events = Some(Arc::new(EventBank { copied, used, live }));
        Ok(())
    }

    fn create_events(&self, copied: &mut Vec<usize>, used: &mut Vec<usize>) -> Result<()> {
        for _ in 0..GPU_RING_MAX {
            copied.push(self.api.event_create()?);
            used.push(self.api.event_create()?);
        }
        Ok(())
    }

    /// Destroys the events of a failed bank creation, or leaks them when the context is no longer usable.
    fn discard_events(&self, copied: Vec<usize>, used: Vec<usize>, primary: Error) -> Result<()> {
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
        combine(Err(primary), cleanup)
    }
}
