//! Expert cache: the adaptive swap batch (arm event, poll/wait, publish swapped slots) and the queued fills from a
//! mapped bank or probe bytes, with admission checks, the copy stream choice and the liveness guard.

use super::original_expert_cache_slots::{check_total, span_layer};
use super::{
    Error, MappedExpertBank, OriginalExpertCache, Rc, ResidentExpertBankSpan, Result, RetainedFill, State, api,
    combine, ffi,
};

impl<'ctx> OriginalExpertCache<'ctx> {
    /// `cudaEventRecord(adapt_ev, adapt_stream)` after a batch of swaps; nothing to do without swaps.
    pub fn arm_swaps(&mut self) -> Result<()> {
        self.ensure_live()?;
        if self.swapping.is_empty() || self.swap_armed {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let operation = self.record_swap_event();
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.swap_armed = true;
        Ok(())
    }
    fn record_swap_event(&mut self) -> Result<()> {
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        if self.swap_event.is_none() {
            self.swap_event = Some(api.create_event()?);
        }
        api.record(self.swap_event.ok_or(Error::ContextPoisoned)?, self.swap_stream.ok_or(Error::ContextPoisoned)?)
    }
    /// True while swaps are queued and not yet published (`!pending.empty()`).
    pub fn swaps_pending(&self) -> bool {
        !self.swapping.is_empty()
    }
    /// The queued swap copies are still running on the copy engine: the batch's event has not completed. Read-only
    /// (nothing is published); an error counts as running.
    pub fn swap_copies_running(&self) -> bool {
        if self.swapping.is_empty() {
            return false;
        }
        let (Some(api), Some(event), true) = (self.api.as_ref(), self.swap_event, self.swap_armed) else { return true };
        let Ok(guard) = self.context.enter() else { return true };
        let running = api.query(event).map(|done| !done).unwrap_or(true);
        let _ = guard.finish();
        running
    }
    /// generate.cpp `apply_pending(false)`: when the batch's event has completed, every swapped slot becomes
    /// resident (`host_res[in] = slot`) and its sources are released. NOT_READY publishes nothing.
    pub fn poll_swaps(&mut self) -> Result<bool> {
        self.ensure_live()?;
        if self.swapping.is_empty() {
            return Ok(true);
        }
        if !self.swap_armed {
            return Ok(false);
        }
        let guard = self.context.enter()?;
        let query = self
            .api
            .as_ref()
            .ok_or(Error::ContextPoisoned)
            .and_then(|api| api.query(self.swap_event.ok_or(Error::ContextPoisoned)?));
        match combine(query, guard.finish()) {
            Err(error) => {
                self.poison();
                Err(error)
            }
            Ok(false) => Ok(false),
            Ok(true) => {
                self.complete_swaps();
                Ok(true)
            }
        }
    }
    pub(in super::super) fn complete_swaps(&mut self) {
        for &slot in &self.swapping {
            if self.states[slot] == State::Queued {
                self.states[slot] = State::Filled;
            }
        }
        self.swapping.clear();
        self.swap_sources.clear();
        self.swap_armed = false;
    }
    /// generate.cpp `apply_pending(true)`: wait for the swaps in flight, then publish them.
    pub fn wait_swaps(&mut self) -> Result<()> {
        self.ensure_live()?;
        if self.swapping.is_empty() {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let wait = self
            .api
            .as_ref()
            .ok_or(Error::ContextPoisoned)
            .and_then(|api| api.synchronize_stream(self.swap_stream.ok_or(Error::ContextPoisoned)?));
        let result = combine(wait, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.complete_swaps();
        Ok(())
    }
    /// Model-free probes only (feature `expert-tier-probe`): fill an admitted slot from caller bytes with a
    /// blocking copy. Production fills come from the registered model bank or the pinned file source only.
    #[cfg(any(test, feature = "expert-tier-probe"))]
    pub fn probe_fill_slot(&mut self, slot: usize, bytes: &[u8]) -> Result<()> {
        self.ensure_live()?;
        let handle = self.probe_target(slot, bytes)?;
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_from(handle, bytes);
        let result = combine(copy, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Filled;
        self.fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        Ok(())
    }
    #[cfg(any(test, feature = "expert-tier-probe"))]
    fn probe_target(&self, slot: usize, bytes: &[u8]) -> Result<ffi::BufferHandle> {
        if self.owners.get(slot).copied().flatten().is_none() || !self.pending.is_empty() || !self.swapping.is_empty() {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        if bytes.is_empty() || bytes.len() > capacity {
            return Err(Error::InvalidSize);
        }
        handle.checked_subspan(capacity, 0, bytes.len())
    }
    pub fn admit(&mut self, layer: usize, expert: usize) -> Result<i32> {
        self.ensure_live()?;
        let slot = self.table.admit(layer, expert);
        if slot >= 0 {
            self.owners[slot as usize] = Some((layer, expert));
        }
        Ok(slot)
    }
    pub(in super::super) fn ensure_live(&self) -> Result<()> {
        if self.failed || self.context.is_poisoned() || self.buffer.is_none() {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    pub(in super::super) fn slot_handle(&self, slot: usize) -> Result<(ffi::BufferHandle, usize)> {
        self.ensure_live()?;
        let (offset, bytes) = self.table.slot_span(slot)?;
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        Ok((b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.bytes, offset, bytes)?, bytes))
    }
    /// Same encoded gate/up/down layout as Original native_expert::Format.
    /// Three immutable registered role slices replace the contiguous host blob;
    /// destination bytes and ordering are identical, with no assembled clone.
    pub fn fill_slot_queued(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.fill_slot_queued_on(slot, bank, spans, false)
    }
    /// `fill_slot_queued` on the cache's own non-blocking stream: other users of the default stream (small synchronous
    /// uploads of the decode phase) do not wait behind the copies. `sync_queued` is still the fence.
    pub fn fill_slot_queued_async(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.fill_slot_queued_on(slot, bank, spans, true)
    }
    pub(in super::super) fn fill_slot_queued_on(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
        own_stream: bool,
    ) -> Result<()> {
        let (handle, capacity) = self.check_fill(slot, &bank, &spans)?;
        self.pending.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        let next_fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        // Retain the real Arc/Rc-backed registered source BEFORE any enqueue.
        self.pending.push(RetainedFill::Mapped { bank, spans: Box::new(spans) });
        let guard = self.context.enter()?;
        let operation = self.copy_pending_fill(handle, capacity, own_stream);
        let result = combine(operation, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Queued;
        self.fills = next_fills;
        Ok(())
    }
    pub(in super::super) fn check_fill(
        &self,
        slot: usize,
        bank: &MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<(ffi::BufferHandle, usize)> {
        self.ensure_live()?;
        let layer = self.fill_layer(bank, spans)?;
        if self.owners.get(slot).copied().flatten() != Some((layer, spans[0].expert() as usize)) {
            return Err(Error::InvalidSize);
        }
        if self.states.get(slot) == Some(&State::Queued) {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        check_total(bank, spans, capacity)?;
        Ok((handle, capacity))
    }
    fn fill_layer(&self, bank: &MappedExpertBank<'ctx>, spans: &[ResidentExpertBankSpan; 3]) -> Result<usize> {
        if self.file_source_digest.is_some() {
            return Err(Error::InvalidSize);
        }
        if !bank.cache_context_matches(self.context) {
            return Err(Error::ContextMismatch);
        }
        if !bank.eligible(spans) {
            return Err(Error::InvalidSize);
        }
        span_layer(spans)
    }
    fn copy_pending_fill(&mut self, handle: ffi::BufferHandle, capacity: usize, own_stream: bool) -> Result<()> {
        let RetainedFill::Mapped { bank, spans } = self.pending.last().ok_or(Error::ContextPoisoned)? else {
            return Err(Error::InvalidSize);
        };
        let stream = Self::fill_stream_for(self.api.as_ref(), &mut self.fill_stream, own_stream)?;
        let mut offset = 0usize;
        for span in spans {
            let source = bank.cache_source(span)?;
            for (at, bytes) in bank.copy_pieces(source) {
                let destination = handle.checked_subspan(capacity, offset + at, bytes)?;
                self.attempted = true;
                self.api.as_ref().ok_or(Error::ContextPoisoned)?.copy(
                    destination.qwen_address(),
                    &source[at..at + bytes],
                    stream,
                )?;
            }
            offset += source.len();
        }
        Ok(())
    }
    /// The default stream, or the cache's own non-blocking fill stream (created on first use).
    pub(in super::super) fn fill_stream_for(
        api: Option<&api::AsyncApi>,
        fill_stream: &mut Option<api::Stream>,
        own_stream: bool,
    ) -> Result<api::Stream> {
        if !own_stream {
            return Ok(api::Stream(0));
        }
        if fill_stream.is_none() {
            *fill_stream = Some(api.ok_or(Error::ContextPoisoned)?.create_stream()?);
        }
        fill_stream.ok_or(Error::ContextPoisoned)
    }
}
