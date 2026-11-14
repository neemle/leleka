//! Validation and per-step preparation of the MoE cache: binding, context and owner health checks, the transient MMQ
//! reserve, the room routine that evicts for a request while protecting lent entries, and plain device upload.

use super::moe_cache_main_entry_routed_source::fill_fns::Room;
use super::{
    CachedMoeMatrix, Context, DeviceBuffer, Error, ModelBinding, MoeWeightCache, MoeWeightDescriptor, Result,
    WORKING_RESERVE, driver_error, room_fits,
};

impl<'ctx> MoeWeightCache<'ctx> {
    fn owners_failed(&self) -> bool {
        self.failed.get()
            || self.context.is_poisoned()
            || self.routed_finite.as_ref().is_some_and(|owner| owner.is_failed())
            || self.routed_workspace.as_ref().is_some_and(|owner| owner.is_failed())
            || self.routed_resident.as_ref().is_some_and(|owner| owner.is_failed())
            || self.mtp_input_workspace.as_ref().is_some_and(|owner| owner.is_failed())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn validate_original_owners(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if let Some(adaptive) = &self.adaptive {
            adaptive.validate(binding)?;
        }
        if let Some(outputs) = &self.routed_outputs {
            outputs.validate(&binding.identity(), context)?;
        }
        if let Some(owner) = &self.ephemeral_routed {
            owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.validate(binding, context)?;
        }
        Ok(())
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn validate_original_owners(&self, _binding: &ModelBinding, _context: &Context<'_>) -> Result<()> {
        Ok(())
    }
    pub(crate) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if self.owners_failed() {
            return Err(Error::CudaExecution);
        }
        self.validate_original_owners(binding, context)?;
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(crate) fn prepare_step(&mut self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        self.validate(binding, context)?;
        self.room(0)
    }
    /// Reserve the genuine caller's live transient peak by evicting immutable
    /// main-cache entries before packet allocations. The normal working reserve
    /// and original padded weight accounting remain separate and unchanged.
    pub(in super::super::super) fn reserve_mmq_transient(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        extra: usize,
    ) -> Result<()> {
        self.validate(binding, context)?;
        self.room(extra)?;
        self.validate(binding, context)
    }
    pub(in super::super) fn room(&mut self, extra: usize) -> Result<()> {
        loop {
            // The typed cap excludes driver modules and other GPU actors.
            // Query actual current-context availability before own-cache
            // admission; a snapshot is not a reservation against other actors.
            let (free, _) = self.context.memory_info().map_err(driver_error)?;
            let physical_room = extra.checked_add(WORKING_RESERVE).is_some_and(|needed| needed <= free);
            if physical_room
                && room_fits(self.context.allocated_bytes(), self.context.budget_bytes(), self.main_bytes, extra)
            {
                return Ok(());
            }
            let key = self.eviction_key(&[])?;
            self.remove_lru_entry(key)?;
            let entry = self.main.remove(&key).ok_or(Error::IdentityMismatch)?;
            self.note_eviction(&key);
            if entry.weight.close().is_err() {
                self.failed.set(true);
                return Err(Error::CudaExecution);
            }
            self.main_bytes = self.main_bytes.checked_sub(entry.charged_bytes).ok_or(Error::Overflow)?;
            self.counters.eviction_bytes = self.counters.eviction_bytes.saturating_add(entry.charged_bytes as u64);
            self.note_permanent_eviction(key, entry.charged_bytes);
        }
    }
    pub(in super::super) fn upload(&mut self, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
        let mut buffer = match self.context.allocate(bytes.len()) {
            Ok(buffer) => buffer,
            Err(error) => {
                self.failed.set(true);
                return Err(driver_error(error));
            }
        };
        if buffer.copy_from(bytes).is_err() {
            self.failed.set(true);
            let _ = buffer.release();
            return Err(Error::CudaExecution);
        }
        self.counters.read_bytes = self.counters.read_bytes.saturating_add(bytes.len() as u64);
        self.counters.upload_bytes = self.counters.upload_bytes.saturating_add(bytes.len() as u64);
        Ok(buffer)
    }
    pub(in super::super) fn main_entry_protected(
        &mut self,
        key: MoeWeightDescriptor,
        protected: &[MoeWeightDescriptor],
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        self.fill_main_entry(key, Room::Protected(protected), Self::build_weight_plain, read)
    }
}
