//! Moved out of the parent module by STRA-338: impl OriginalExpertCache (4).

#[allow(unused_imports)]
use super::*;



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
        if !bank.cache_context_matches(self.context) || !bank.eligible(spans) {
            return Err(Error::ContextMismatch);
        }
        let layer = match spans[0].role() {
            TensorRole::Layer { layer, .. } => usize::from(layer),
            _ => return Err(Error::InvalidSize),
        };
        if self.owners.get(slot).copied().flatten() != Some((layer, spans[0].expert() as usize))
            || self.states.get(slot) != Some(&State::Filled)
        {
            return Err(Error::InvalidSize);
        }
        let count = spans.iter().try_fold(0usize, |n, s| {
            n.checked_add(s.bytes().len()).ok_or(Error::InvalidSize)
        })?;
        let (handle, capacity) = self.slot_handle(slot)?;
        let handle = handle.checked_subspan(capacity, 0, count)?;
        let mut got = Vec::new();
        got.try_reserve_exact(count)
            .map_err(|_| Error::HostAllocation)?;
        got.resize(count, 0);
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(handle, &mut got);
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.poison();
            std::mem::forget(got);
            return combine(combine(copy, sync), guard.finish());
        }
        combine(combine(copy, sync), guard.finish())?;
        let mut offset = 0;
        for span in spans {
            let source = bank.cache_source(span)?;
            if got[offset..offset + source.len()] != *source {
                self.states[slot] = State::NeedsRefill;
                return Err(Error::InvalidDriverValue(
                    "Original expert cache source byte mismatch",
                ));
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
    pub fn choose_loan(
        &self,
        requested: usize,
        auto: bool,
        auto_max: usize,
        context: usize,
        lend_percent: usize,
        needed: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Option<(usize, usize)>> {
        self.ensure_live()?;
        self.table
            .choose_loan(requested, auto, auto_max, context, lend_percent, needed)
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
        let prefix = OriginalCachePrefix {
            table: &self.table,
            states: &self.states[..first],
        };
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
        Ok(if *state == State::NeedsRefill {
            self.owners[slot]
        } else {
            None
        })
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
            std::mem::forget(std::mem::take(&mut self.pending));
            std::mem::forget(std::mem::take(&mut self.swap_sources));
            if let Some(buffer) = self.buffer.take() {
                std::mem::forget(buffer);
            }
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
            return drain.and(Err(Error::ContextPoisoned));
        }
        self.failed = true;
        self.pending.clear();
        let mut released = Ok(());
        if self.swap_event.is_some() || self.swap_stream.is_some() || self.fill_stream.is_some() {
            let guard = self.context.enter()?;
            if let Some(api) = self.api.as_ref() {
                if let Some(event) = self.swap_event.take() {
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
        let released = combine(released, self.buffer.take().ok_or(Error::ContextPoisoned)?.release());
        self.api.take();
        released
    }
}
