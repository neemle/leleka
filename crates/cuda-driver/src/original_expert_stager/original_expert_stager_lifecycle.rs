//! `OriginalExpertStager` from `start` through `drain`, `take_completed` and `close` (quiesce workers, retire slots),
//! and its `Drop`.
//! Apart from `stager_workers`, which is the worker side.

use super::{
    DeviceBuffer, Error, Flight, MAX_JOBS, Ordering, OriginalExpertStager, OriginalGpuStream, OriginalStagerBatch,
    OriginalStagerCompleted, OriginalStagerJob, Result, Shared, Source, combine,
};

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
        if self.start_rejected(&jobs, &destinations) {
            return Err(Error::InvalidSize);
        }
        stream.validate_context(self.context)?;
        self.check_destinations(&destinations)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        // All genuine span/whole-source geometry is admitted before any worker write.
        for job in &jobs {
            source.job(job, self.blob_bytes)?;
        }
        publish_jobs(&self.shared, source, self.blob_bytes, &jobs, generation)?;
        self.flight = Some(Flight { jobs, destinations, stream, next: 0, drained: false });
        self.generation = generation;
        self.shared.cv.notify_all();
        Ok(OriginalStagerBatch { stager: self, finished: false })
    }
    fn start_rejected(&self, jobs: &Vec<OriginalStagerJob>, destinations: &Vec<DeviceBuffer<'ctx>>) -> bool {
        self.external
            || self.flight.is_some()
            || jobs.is_empty()
            || jobs.len() > MAX_JOBS
            || jobs.capacity() > MAX_JOBS
            || destinations.is_empty()
            || destinations.len() > 256
            || destinations.capacity() > 256
    }
    fn check_destinations(&self, destinations: &[DeviceBuffer<'ctx>]) -> Result<()> {
        for buffer in destinations {
            if !std::ptr::eq(buffer.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            buffer.handle.ok_or(Error::ContextPoisoned)?.validate_extent(buffer.bytes)?;
        }
        Ok(())
    }
    pub(super) fn drain(&mut self) -> Result<()> {
        self.shared.stop(self.generation);
        let workers = if self.shared.failed.load(Ordering::Acquire) { Err(self.shared.error()) } else { Ok(()) };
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
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        let drained = self.drain();
        let result = self.quiesce_workers(drained);
        if result.is_err() || self.context.is_poisoned() {
            self.context.poison();
            self.context.retain_driver();
            self.leak_owners();
            self.closed = true;
            return combine(result, Err(Error::ContextPoisoned));
        }
        let cleanup = self.retire_slots();
        if cleanup.is_err() {
            self.context.poison();
            self.context.retain_driver();
            self.leak_owners();
        } else {
            self.stream_events.take();
            self.source.take();
            self.flight.take();
        }
        self.closed = true;
        cleanup
    }
    /// Tells every worker to quit and joins them; folds their failures into `result`.
    fn quiesce_workers(&mut self, mut result: Result<()>) -> Result<()> {
        if let Ok(mut work) = self.shared.work.lock() {
            work.quit = true;
        } else {
            result = combine(result, Err(Error::ContextPoisoned));
        }
        self.shared.cv.notify_all();
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                result = combine(result, Err(Error::InvalidDriverValue("Original Stager join")));
            }
        }
        if self.shared.failed.load(Ordering::Acquire) {
            result = combine(result, Err(self.shared.error()));
        }
        result
    }
    /// An uncertain context never frees: every owner the device may still touch is leaked.
    fn leak_owners(&mut self) {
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
    }
    /// Waits for every slot event, then destroys the events and frees the pinned buffers.
    fn retire_slots(&mut self) -> Result<()> {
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
        Ok(self.flight.take().map(|f| OriginalStagerCompleted { destinations: f.destinations, stream: f.stream }))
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

/// Publishes the jobs of `generation` to the workers under the predicate mutex.
fn publish_jobs(
    shared: &Shared,
    source: &Source,
    blob_bytes: usize,
    jobs: &[OriginalStagerJob],
    generation: u32,
) -> Result<()> {
    let mut work = shared.work.lock().map_err(|_| Error::ContextPoisoned)?;
    work.jobs.clear();
    for job in jobs {
        work.jobs.push(source.job(job, blob_bytes)?);
    }
    for ready in shared.ready.iter().take(jobs.len()) {
        ready.store(0, Ordering::Relaxed);
    }
    shared.issued.store(0, Ordering::Release);
    shared.head.store((u64::from(generation) << 32) | ((jobs.len() as u64) << 16), Ordering::Release);
    // Publication under the same predicate mutex prevents a late old-generation
    // worker seeing generation before its head/actual retained job owners exist.
    work.generation = generation;
    Ok(())
}
