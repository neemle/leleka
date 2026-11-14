//! Expert cache audits and loans: read-back byte verification of a filled slot against its source, lending the cache
//! tail slots to a prefill (choose_loan, lend_prefill_tail, needs_refill), plus poison, close and leak-all teardown.

use super::original_expert_cache_open_and_slots::span_layer;
use super::{
    Error, MappedExpertBank, OriginalCachePrefix, OriginalExpertCache, OriginalPrefillArena, PrefillLayoutOptions,
    ResidentExpertBankSpan, Result, State, combine, ffi,
};

impl<'ctx> OriginalExpertCache<'ctx> {
    /// Actual startup byte audit against the same retained source. Neither
    /// finite values nor successful allocation substitutes for this readback.
    pub fn verify_slot(
        &mut self,
        slot: usize,
        bank: &MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.sync_queued()?;
        self.check_verify(slot, bank, spans)?;
        let count = spans.iter().try_fold(0usize, |n, s| n.checked_add(s.bytes().len()).ok_or(Error::InvalidSize))?;
        let (handle, capacity) = self.slot_handle(slot)?;
        let handle = handle.checked_subspan(capacity, 0, count)?;
        let got = self.read_slot_back(handle, count)?;
        self.compare_spans(slot, bank, spans, &got)
    }
    fn check_verify(
        &self,
        slot: usize,
        bank: &MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        if !bank.cache_context_matches(self.context) || !bank.eligible(spans) {
            return Err(Error::ContextMismatch);
        }
        let layer = span_layer(spans)?;
        if self.owners.get(slot).copied().flatten() != Some((layer, spans[0].expert() as usize))
            || self.states.get(slot) != Some(&State::Filled)
        {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    fn compare_spans(
        &mut self,
        slot: usize,
        bank: &MappedExpertBank<'ctx>,
        spans: &[ResidentExpertBankSpan; 3],
        got: &[u8],
    ) -> Result<()> {
        let mut offset = 0;
        for span in spans {
            let source = bank.cache_source(span)?;
            if got[offset..offset + source.len()] != *source {
                self.states[slot] = State::NeedsRefill;
                return Err(Error::InvalidDriverValue("Original expert cache source byte mismatch"));
            }
            offset += source.len();
        }
        Ok(())
    }
    /// Private consumers receive checked nonowning handles only after genuine
    /// completion. No synthetic DeviceBuffer is minted for a slot subspan.
    pub(crate) fn completed_slot(&self, slot: usize) -> Result<(ffi::BufferHandle, usize)> {
        if self.states.get(slot) != Some(&State::Filled) {
            return Err(Error::InvalidSize);
        }
        self.slot_handle(slot)
    }
    /// The chunk and slot count the prompt may borrow from the cache tail (see `LoanRequest`).
    pub fn choose_loan(
        &self,
        request: crate::original_expert_slots::LoanRequest,
        needed: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Option<(usize, usize)>> {
        self.ensure_live()?;
        self.table.choose_loan(request, needed)
    }
    /// generate.cpp `part_slots`: the slots from the end of the cache that hold `bytes_needed`.
    pub fn lend_slots(&self, bytes_needed: usize) -> Result<usize> {
        self.ensure_live()?;
        self.table.lend_slots(bytes_needed)
    }
    /// Holding this owner excludes every cache refill/use through &mut self.
    /// Overwritten residents remain NeedsRefill after the loan ends until their
    /// real original bytes have been copied and fenced again.
    pub fn lend_prefill_tail<'loan>(
        &'loan mut self,
        slots: usize,
        options: PrefillLayoutOptions,
    ) -> Result<OriginalPrefillArena<'loan, 'ctx>> {
        if crate::arch_ptx::chunk_drain() {
            self.context.synchronize()?;
        }
        self.sync_queued()?;
        let (offset, bytes) = self.table.loan_span(slots)?;
        if options.carve()?.source_bytes_needed > bytes {
            return Err(Error::BudgetExceeded);
        }
        let first = self.table.slots() - slots;
        for state in &mut self.states[first..] {
            if *state == State::Filled {
                *state = State::NeedsRefill;
            }
        }
        let prefix = OriginalCachePrefix { table: &self.table, states: &self.states[..first] };
        OriginalPrefillArena::from_cache_tail(
            self.buffer.as_mut().ok_or(Error::ContextPoisoned)?,
            offset,
            bytes,
            options,
            prefix,
        )
    }
    pub fn needs_refill(&self, slot: usize) -> Result<Option<(usize, usize)>> {
        self.ensure_live()?;
        let state = self.states.get(slot).ok_or(Error::InvalidSize)?;
        Ok(if *state == State::NeedsRefill { self.owners[slot] } else { None })
    }
    pub(in super::super) fn poison(&mut self) {
        self.failed = true;
        self.context.poison();
        self.context.retain_driver();
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.buffer.is_none() {
            return Ok(());
        }
        let drain = self.sync_queued();
        if drain.is_err() || self.context.is_poisoned() {
            self.poison();
            self.leak_all();
            return drain.and(Err(Error::ContextPoisoned));
        }
        self.failed = true;
        self.pending.clear();
        // An outer error is a failed context entry, which skips the buffer release exactly as before.
        let released = self.release_streams()?;
        let released = combine(released, self.buffer.take().ok_or(Error::ContextPoisoned)?.release());
        self.api.take();
        released
    }
    /// An uncertain context never frees: every retained owner and the driver table are leaked.
    fn leak_all(&mut self) {
        std::mem::forget(std::mem::take(&mut self.pending));
        std::mem::forget(std::mem::take(&mut self.swap_sources));
        if let Some(buffer) = self.buffer.take() {
            std::mem::forget(buffer);
        }
        if let Some(api) = self.api.take() {
            std::mem::forget(api);
        }
    }
    /// Destroys the adaptive and fill streams and the swap and fill events; the outer error is a failed context entry.
    fn release_streams(&mut self) -> Result<Result<()>> {
        let mut released = Ok(());
        let events = self.swap_event.is_some() || self.fill_event.is_some();
        if events || self.swap_stream.is_some() || self.fill_stream.is_some() {
            let guard = self.context.enter()?;
            if let Some(api) = self.api.as_ref() {
                for event in [self.swap_event.take(), self.fill_event.take()].into_iter().flatten() {
                    released = combine(released, api.destroy_event(event));
                }
                if let Some(stream) = self.fill_stream.take() {
                    released = combine(released, api.destroy_stream(stream));
                }
                if let Some(stream) = self.swap_stream.take() {
                    released = combine(released, api.destroy_stream(stream));
                }
            }
            released = combine(released, guard.finish());
        }
        Ok(released)
    }
}
