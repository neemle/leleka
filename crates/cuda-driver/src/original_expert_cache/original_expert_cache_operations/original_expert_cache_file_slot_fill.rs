//! Expert cache: fills of a slot from a file-backed expert blob, queued or blocking, with the source-digest and
//! owner checks, host-byte accounting of pending fills, read-back verification of a slot and the queue sync.

use super::{
    Error, MappedExpertBank, OriginalExpertCache, Rc, ResidentExpertBankSpan, Result, RetainedFill, State, api,
    combine, ffi,
};

impl<'ctx> OriginalExpertCache<'ctx> {
    /// Original contiguous G/U/D startup/refill: one actual H2D on the default
    /// stream. The authentic assembled source and its admitted FD/context stay
    /// owned by this cache until the batch fence. A table admission is not a hit.
    pub fn fill_file_slot_queued(&mut self, slot: usize, blob: crate::OriginalFileExpertBlob<'ctx>) -> Result<()> {
        self.ensure_live()?;
        blob.validate_context(self.context)?;
        let digest = blob.source_digest();
        let handle = self.check_file_queue(slot, &blob, digest)?;
        let next_fills = self.retain_file(blob, digest)?;
        let guard = self.context.enter()?;
        let copy = self.copy_pending_file(handle);
        let result = combine(copy, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Queued;
        self.fills = next_fills;
        Ok(())
    }
    fn check_file_queue(
        &self,
        slot: usize,
        blob: &crate::OriginalFileExpertBlob<'ctx>,
        digest: [u8; 32],
    ) -> Result<ffi::BufferHandle> {
        if self.digest_conflict(digest) || self.pending.iter().any(|fill| matches!(fill, RetainedFill::Mapped { .. })) {
            return Err(Error::InvalidSize);
        }
        if self.owner_mismatch(slot, blob) || self.states.get(slot) == Some(&State::Queued) {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        if blob.bytes().len() > capacity {
            return Err(Error::ShapeMismatch { expected: capacity, actual: blob.bytes().len() });
        }
        Ok(handle)
    }
    /// The cache is bound to one file source: another digest, or bytes already filled from a bank, conflicts.
    fn digest_conflict(&self, digest: [u8; 32]) -> bool {
        self.file_source_digest.is_some_and(|bound| bound != digest)
            || self.file_source_digest.is_none() && self.states.iter().any(|s| *s != State::Empty)
    }
    fn owner_mismatch(&self, slot: usize, blob: &crate::OriginalFileExpertBlob<'ctx>) -> bool {
        self.owners.get(slot).copied().flatten() != Some((usize::from(blob.layer()), blob.expert() as usize))
    }
    /// Retains the assembled blob and binds the digest; returns the fill count to publish on success.
    fn retain_file(&mut self, blob: crate::OriginalFileExpertBlob<'ctx>, digest: [u8; 32]) -> Result<u64> {
        self.pending.try_reserve(1).map_err(|_| Error::HostAllocation)?;
        let next_fills = self.fills.checked_add(1).ok_or(Error::InvalidSize)?;
        self.pending.push(RetainedFill::File(blob));
        self.file_source_digest = Some(digest);
        Ok(next_fills)
    }
    fn copy_pending_file(&mut self, handle: ffi::BufferHandle) -> Result<()> {
        let RetainedFill::File(blob) = self.pending.last().ok_or(Error::ContextPoisoned)? else {
            return Err(Error::InvalidSize);
        };
        blob.validate_context(self.context)?;
        self.attempted = true;
        self.api.as_ref().ok_or(Error::ContextPoisoned)?.copy(handle.qwen_address(), blob.bytes(), api::Stream(0))
    }
    /// Actual retained host charge for pending owned file assemblies, so the
    /// caller subtracts it before assembling the next expert in a startup batch.
    pub fn pending_file_host_bytes(&self) -> Result<usize> {
        self.ensure_live()?;
        let metadata = self
            .pending
            .capacity()
            .checked_mul(std::mem::size_of::<RetainedFill<'ctx>>())
            .ok_or(Error::BudgetExceeded)?;
        self.pending.iter().try_fold(metadata, |n, fill| match fill {
            RetainedFill::File(blob) => n
                .checked_add(blob.bytes().len())
                .and_then(|n| n.checked_add(blob.retained_metadata_bytes()))
                .ok_or(Error::BudgetExceeded),
            RetainedFill::Mapped { .. } => Ok(n),
        })
    }
    /// Startup uses Original's blocking cudaMemcpy semantics, rather than
    /// substituting a queued batch. The same owned blob survives uncertain DMA.
    pub fn fill_file_slot_blocking(&mut self, slot: usize, blob: crate::OriginalFileExpertBlob<'ctx>) -> Result<()> {
        self.ensure_live()?;
        blob.validate_context(self.context)?;
        if !self.pending.is_empty() {
            return Err(Error::InvalidSize);
        }
        let digest = blob.source_digest();
        let handle = self.check_file_blocking(slot, &blob, digest)?;
        let next_fills = self.retain_file(blob, digest)?;
        let guard = self.context.enter()?;
        self.attempted = true;
        let copy = self.copy_pending_file_blocking(handle);
        let result = combine(copy, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        self.states[slot] = State::Filled;
        self.fills = next_fills;
        self.attempted = false;
        self.pending.clear();
        Ok(())
    }
    fn check_file_blocking(
        &self,
        slot: usize,
        blob: &crate::OriginalFileExpertBlob<'ctx>,
        digest: [u8; 32],
    ) -> Result<ffi::BufferHandle> {
        if self.digest_conflict(digest) || self.owner_mismatch(slot, blob) {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        handle.checked_subspan(capacity, 0, blob.bytes().len())
    }
    fn copy_pending_file_blocking(&mut self, handle: ffi::BufferHandle) -> Result<()> {
        let RetainedFill::File(blob) = self.pending.last().ok_or(Error::ContextPoisoned)? else {
            return Err(Error::InvalidSize);
        };
        blob.validate_context(self.context)?;
        self.context.driver.api.copy_from(handle, blob.bytes())
    }
    pub fn verify_file_slot(&mut self, slot: usize, blob: &crate::OriginalFileExpertBlob<'ctx>) -> Result<()> {
        self.sync_queued()?;
        blob.validate_context(self.context)?;
        if self.file_source_digest != Some(blob.source_digest())
            || self.owner_mismatch(slot, blob)
            || self.states.get(slot) != Some(&State::Filled)
        {
            return Err(Error::InvalidSize);
        }
        let (handle, capacity) = self.slot_handle(slot)?;
        let count = blob.bytes().len();
        let handle = handle.checked_subspan(capacity, 0, count)?;
        let got = self.read_slot_back(handle, count)?;
        if got.as_slice() != blob.bytes() {
            self.states[slot] = State::NeedsRefill;
            return Err(Error::InvalidDriverValue("Original expert cache source byte mismatch"));
        }
        Ok(())
    }
    /// Reads `count` bytes of a slot back to the host; an uncertain sync leaks the staging buffer.
    pub(super) fn read_slot_back(&mut self, handle: ffi::BufferHandle, count: usize) -> Result<Vec<u8>> {
        let mut got = Vec::new();
        got.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
        got.resize(count, 0);
        let guard = self.context.enter()?;
        let copy = self.context.driver.api.copy_to(handle, &mut got);
        let sync = self.context.driver.api.synchronize();
        if sync.is_err() {
            self.poison();
            std::mem::forget(got);
            return combine(combine(copy, sync), guard.finish()).map(|()| Vec::new());
        }
        combine(combine(copy, sync), guard.finish())?;
        Ok(got)
    }
    /// Exactly one default-stream fence for all preceding startup/refill copies.
    /// NOT_READY/transport errors never publish the table as usable GPU weights.
    pub fn sync_queued(&mut self) -> Result<()> {
        self.wait_swaps()?;
        self.ensure_live()?;
        if !self.attempted {
            return Ok(());
        }
        let guard = self.context.enter()?;
        let wait = self.api.as_ref().ok_or(Error::ContextPoisoned)?.synchronize_stream(api::Stream(0));
        let wait = match (wait, self.fill_stream, self.api.as_ref()) {
            (Ok(()), Some(stream), Some(api)) => api.synchronize_stream(stream),
            (wait, _, _) => wait,
        };
        let result = combine(wait, guard.finish());
        if result.is_err() {
            self.poison();
            return result;
        }
        for state in &mut self.states {
            if *state == State::Queued {
                *state = State::Filled;
            }
        }
        self.attempted = false;
        self.pending.clear();
        Ok(())
    }
    pub fn fill_slot_blocking(
        &mut self,
        slot: usize,
        bank: Rc<MappedExpertBank<'ctx>>,
        spans: [ResidentExpertBankSpan; 3],
    ) -> Result<()> {
        self.fill_slot_queued(slot, bank, spans)?;
        self.sync_queued()
    }
}
