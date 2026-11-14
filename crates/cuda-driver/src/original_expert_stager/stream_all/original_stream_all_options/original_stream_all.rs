//! The live stream-all scope: inline or threaded issue of copy jobs, health checks, releasing unused experts to the
//! copy/used event ring, consume_layer for producers, issuer join, cleanup, and a Drop that retains owners on failure.

use super::{
    BufferHandle, Entry, Error, ORIGINAL_MMQ_GROUP, Ordering, OriginalGpuStream, OriginalStreamAll,
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember, Result, abi, combine,
    thread,
};

mod walk;

impl OriginalStreamAll<'_, '_, '_, '_> {
    pub(in super::super) fn issue_inline(&mut self, limit: usize) -> Result<()> {
        while self.issuer.issued.load(Ordering::Acquire) < limit.min(self.issuer.entries.len()) {
            let k = self.issuer.issued.load(Ordering::Acquire);
            let api = &self.stager.api;
            let shared = &self.issuer;
            let stager = &self.stager.shared;
            let r =
                self.copy.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s| shared.issue_one(api, stager, s, k));
            if let Err(e) = r {
                self.issuer.failed.store(true, Ordering::Release);
                return Err(e);
            }
        }
        Ok(())
    }
    pub(in super::super) fn healthy(&self) -> Result<()> {
        if self.stager.is_failed() || self.issuer.failed.load(Ordering::Acquire) {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub(in super::super) fn give_back(&mut self) -> Result<()> {
        self.issuer.consumed.store(self.cursor, Ordering::Release);
        if self.thread.is_none() {
            self.issue_inline(self.cursor.saturating_add(self.issuer.ring))?;
        }
        Ok(())
    }
    pub(in super::super) fn release_unused(&mut self, end_expert: u32, layer_end: usize) -> Result<()> {
        while self.cursor < layer_end && self.issuer.entries[self.cursor].expert < end_expert {
            self.healthy()?;
            let sl = self.cursor % self.issuer.ring;
            let api = &self.stager.api;
            let event = self.issuer.events.used[sl];
            self.compute.as_mut().ok_or(Error::ContextPoisoned)?.with_enqueue(|s| api.record(event, s))?;
            self.cursor += 1;
            self.give_back()?;
        }
        Ok(())
    }
    /// Actual producer reads/gathers the blob within this closed callback. It
    /// must enqueue its last blob read before returning; used is recorded then.
    /// No whole finite/model capability is returned by stream transport itself.
    pub(crate) fn consume_layer(
        &mut self,
        layer: u8,
        experts: &[u32],
        producer: impl FnMut(u32, BufferHandle, usize, &mut OriginalGpuStream<'_>) -> Result<()>,
    ) -> Result<()> {
        self.healthy()?;
        self.check_layer(layer, experts)?;
        self.walk_layer(layer, experts, producer, |scope, layer, e| {
            scope
                .rows
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .cache_expert_span(layer as usize, e as usize)?
                .ok_or(Error::InvalidQwenShape)
        })
    }
    pub(in super::super) fn cleanup(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.issuer.stop.store(true, Ordering::Release);
        let mut result = self.join_issuer();
        if self.issuer.failed.load(Ordering::Acquire) {
            result = combine(result, Err(self.issuer.error()));
        }
        self.stager.shared.stop(self.stager.generation);
        result = combine(result, self.source_lease_current());
        if self.stager.shared.failed.load(Ordering::Acquire) {
            result = combine(result, Err(self.stager.shared.error()));
        }
        result =
            combine(result, self.copy.as_ref().map_or(Err(Error::ContextPoisoned), OriginalGpuStream::synchronize));
        result =
            combine(result, self.compute.as_ref().map_or(Err(Error::ContextPoisoned), OriginalGpuStream::synchronize));
        if result.is_err() || self.stager.context.is_poisoned() {
            self.retain_after_failure();
        }
        self.stager.external = false;
        self.finished = true;
        result
    }
    fn join_issuer(&mut self) -> Result<()> {
        let mut result = Ok(());
        if let Some(t) = self.thread.take() {
            if t.join().is_err() {
                result = Err(Error::InvalidDriverValue("Original issuer join"));
            }
        }
        result
    }
    fn source_lease_current(&self) -> Result<()> {
        if let Some(source) = self.stager.source.as_ref() {
            if let Some(file) = &source.file {
                return file.lease.validate_current().map_err(|_| Error::InvalidSize);
            }
        }
        Ok(())
    }
    /// A failed or uncertain scope poisons the context and retains every owner a device operation may still touch.
    fn retain_after_failure(&mut self) {
        self.stager.shared.failed.store(true, Ordering::Release);
        self.stager.context.poison();
        self.stager.context.retain_driver();
        if let Some(mut rows) = self.rows.take() {
            rows.mark_failed();
            std::mem::forget(rows);
        }
        if let Some(s) = self.copy.take() {
            std::mem::forget(s);
        }
        if let Some(s) = self.compute.take() {
            std::mem::forget(s);
        }
        std::mem::forget(self.issuer.clone());
        std::mem::forget(self.stager.api.clone());
    }
}
impl Drop for OriginalStreamAll<'_, '_, '_, '_> {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}
