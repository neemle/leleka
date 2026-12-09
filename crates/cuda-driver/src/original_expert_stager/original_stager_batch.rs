//! One in-flight batch of the expert stager: ordered issue of staged jobs to device destinations, finish and Drop of
//! the batch, the assembled file blob accessors, and the stager's file-source blob and job construction.

use super::{
    Context, DeviceBuffer, Error, FileExpertSourceLease, HEADROOM, LayerRole, Ordering, OriginalExpertStager,
    OriginalFileExpertBlob, OriginalGpuStream, OriginalStagerBatch, OriginalStagerCompleted, OriginalStagerJob, Result,
    SOURCE_CAP, Source, abi, available_memory, size_of, thread,
};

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
        let (raw, target) = self.issue_target(job, destination, offset)?;
        self.wait_ready(job)?;
        let slot = job % self.stager.slots.len();
        let host = &self.stager.slots[slot].buffer;
        let event = self.stager.slots[slot].event;
        let api = &self.stager.api;
        let flight = self.stager.flight.as_mut().ok_or(Error::InvalidSize)?;
        let result = flight
            .stream
            .with_enqueue(|stream| api.issue(target, host, raw.bytes(), abi::StreamEvent { stream, event }));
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
    /// The checked source job and destination span of job `job`; nothing is published yet.
    fn issue_target(
        &self,
        job: usize,
        destination: usize,
        offset: usize,
    ) -> Result<(abi::CopyJob, crate::ffi::BufferHandle)> {
        let flight = self.stager.flight.as_ref().ok_or(Error::InvalidSize)?;
        if job != flight.next || job >= flight.jobs.len() {
            return Err(Error::InvalidSize);
        }
        let buffer = flight.destinations.get(destination).ok_or(Error::InvalidSize)?;
        let raw = self
            .stager
            .source
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .job(&flight.jobs[job], self.stager.blob_bytes)?;
        let target = buffer.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(buffer.bytes, offset, raw.bytes())?;
        Ok((raw, target))
    }
    /// Spins until a worker has staged job `job` into its ring slot.
    fn wait_ready(&self, job: usize) -> Result<()> {
        while self.stager.shared.ready[job].load(Ordering::Acquire) == 0 {
            if self.stager.shared.failed.load(Ordering::Acquire) {
                return Err(self.stager.shared.error());
            }
            thread::yield_now();
        }
        Ok(())
    }
    /// Only real destination objects can be consumed by closed GPU producers.
    /// This is addressability, not a finite or copy-completion certificate. The
    /// caller must install its genuine copied/used event ordering independently.
    pub fn with_destinations<T>(&self, callback: impl FnOnce(&[DeviceBuffer<'ctx>]) -> Result<T>) -> Result<T> {
        if self.stager.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        callback(&self.stager.flight.as_ref().ok_or(Error::InvalidSize)?.destinations)
    }
    pub fn finish(mut self) -> Result<OriginalStagerCompleted<'ctx>> {
        self.stager.drain()?;
        let flight = self.stager.flight.take().ok_or(Error::InvalidSize)?;
        self.finished = true;
        Ok(OriginalStagerCompleted { destinations: flight.destinations, stream: flight.stream })
    }
}
impl Drop for OriginalStagerBatch<'_, '_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.stager.drain();
        }
    }
}
impl<'ctx> OriginalStagerCompleted<'ctx> {
    pub fn into_parts(self) -> (Vec<DeviceBuffer<'ctx>>, OriginalGpuStream<'ctx>) {
        (self.destinations, self.stream)
    }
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
        self.source.validate_current().map_err(|_| Error::InvalidSize)?;
        let total = [LayerRole::FfnGateExperts, LayerRole::FfnUpExperts, LayerRole::FfnDownExperts]
            .into_iter()
            .try_fold(0usize, |n, r| {
                n.checked_add(self.source.member(self.layer, r).map_err(|_| Error::InvalidSize)?.expert_bytes())
                    .ok_or(Error::InvalidSize)
            })?;
        let experts = self.source.member(self.layer, LayerRole::FfnGateExperts).map_or(0, |m| m.experts());
        if self.expert as usize >= experts || self.bytes.len() != total {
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
        file.lease.validate_current().map_err(|_| Error::InvalidSize)?;
        Ok(file.lease.as_ref())
    }
    pub fn file_blob(&self, layer: u8, expert: u32, host_allowance: usize) -> Result<OriginalFileExpertBlob<'ctx>> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        let file = source.file.as_ref().ok_or(Error::InvalidQwenShape)?;
        file.lease.validate_current().map_err(|_| Error::InvalidSize)?;
        let raw = source.raw_at(layer, expert, self.blob_bytes)?;
        self.admit_blob(source, raw.bytes(), host_allowance)?;
        let bytes = raw.owned_blob()?;
        file.lease.validate_current().map_err(|_| Error::InvalidSize)?;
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
    /// Host charge and free-memory admission of one assembled blob of `raw_bytes`.
    fn admit_blob(&self, source: &Source, raw_bytes: usize, host_allowance: usize) -> Result<()> {
        let charge = raw_bytes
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
        Ok(())
    }
    /// Only this actual transient source can mint its jobs; arbitrary caller
    /// layer/expert values are bounded selectors, not a source capability.
    pub fn file_job(&self, layer: u8, expert: u32) -> Result<OriginalStagerJob> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        let file = source.file.as_ref().ok_or(Error::InvalidQwenShape)?;
        file.lease.validate_current().map_err(|_| Error::InvalidSize)?;
        source.raw_at(layer, expert, self.blob_bytes)?;
        Ok(OriginalStagerJob { spans: None, file: Some((layer, expert)) })
    }
}
