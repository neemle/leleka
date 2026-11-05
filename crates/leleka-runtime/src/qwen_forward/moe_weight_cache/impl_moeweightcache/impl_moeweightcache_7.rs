//! Moved out of the parent module by STRA-338: impl MoeWeightCache (7).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MoeWeightCache<'ctx> {
    pub(crate) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        if self.failed.get()
            || self.context.is_poisoned()
            || self
                .routed_finite
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
            || self
                .routed_workspace
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
            || self
                .routed_resident
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
            || self
                .mtp_input_workspace
                .as_ref()
                .is_some_and(|owner| owner.is_failed())
        {
            return Err(Error::CudaExecution);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(adaptive) = &self.adaptive {
            adaptive.validate(binding)?;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(outputs) = &self.routed_outputs {
            outputs.validate(&binding.identity(), context)?;
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(owner) = &self.ephemeral_routed {
            owner
                .try_borrow()
                .map_err(|_| Error::IdentityMismatch)?
                .validate(binding, context)?;
        }
        if !self.binding.matches(&binding.identity()) || !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(crate) fn prepare_step(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<()> {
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
            let physical_room = extra
                .checked_add(WORKING_RESERVE)
                .is_some_and(|needed| needed <= free);
            if physical_room
                && room_fits(
                    self.context.allocated_bytes(),
                    self.context.budget_bytes(),
                    self.main_bytes,
                    extra,
                )
            {
                return Ok(());
            }
            let key = self.eviction_key(&[])?;
            self.remove_lru_entry(key)?;
            let entry = self.main.remove(&key).ok_or(Error::IdentityMismatch)?;
            if entry.weight.close().is_err() {
                self.failed.set(true);
                return Err(Error::CudaExecution);
            }
            self.main_bytes = self
                .main_bytes
                .checked_sub(entry.charged_bytes)
                .ok_or(Error::Overflow)?;
            self.counters.eviction_bytes = self
                .counters
                .eviction_bytes
                .saturating_add(entry.charged_bytes as u64);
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
        self.counters.upload_bytes = self
            .counters
            .upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(buffer)
    }
    pub(in super::super) fn main_entry_protected(
        &mut self,
        key: MoeWeightDescriptor,
        protected: &[MoeWeightDescriptor],
        read: impl FnOnce() -> Result<Box<[u8]>>,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        let hit = self.main.contains_key(&key);
        if self.is_pinned(key) && !hit {
            return Err(Error::IdentityMismatch);
        }
        self.note_profile_request(key, hit);
        self.age = self.age.checked_add(1).ok_or(Error::Overflow)?;
        if hit {
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            self.commit_lru_updates(update, 1)?;
            self.counters.hits = self.counters.hits.saturating_add(1);
        } else {
            self.counters.misses = self.counters.misses.saturating_add(1);
            let dual = self.weight_layout(key)?;
            let charged_bytes = dual.map_or(key.bytes, |(_, bytes)| bytes);
            self.room_protected(charged_bytes, protected)?;
            self.reserve_main(1)?;
            let update = self.prepare_lru_updates(&[(key, self.age)])?;
            let bytes = read()?;
            if bytes.len() != key.bytes {
                return Err(Error::InvalidDimension);
            }
            let weight = if let Some((format, expected)) = dual {
                let owner = match self.context.mmq_weights(format, &bytes) {
                    Ok(owner) => owner,
                    Err(error) => {
                        if self.context.is_poisoned() {
                            self.failed.set(true);
                        }
                        return Err(driver_error(error));
                    }
                };
                if owner.allocated_bytes() != expected {
                    let cleanup = owner.close();
                    if cleanup.is_err() {
                        self.failed.set(true);
                    }
                    return Err(Error::IdentityMismatch);
                }
                self.counters.read_bytes =
                    self.counters.read_bytes.saturating_add(bytes.len() as u64);
                self.counters.upload_bytes = self
                    .counters
                    .upload_bytes
                    .saturating_add(charged_bytes as u64);
                EncodedWeight::Dual(format, owner)
            } else {
                EncodedWeight::Raw(self.upload(&bytes)?)
            };
            let main_bytes = self
                .main_bytes
                .checked_add(charged_bytes)
                .ok_or(Error::Overflow)?;
            if let Err(primary) = self.commit_lru_updates(update, 1) {
                if weight.close().is_err() {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            self.main_bytes = main_bytes;
            self.main.insert(
                key,
                Entry {
                    weight,
                    charged_bytes,
                    age: self.age,
                },
            );
        }
        self.note_permanent_lookup(key, hit);
        let entry = self.main.get_mut(&key).ok_or(Error::IdentityMismatch)?;
        entry.age = self.age;
        Ok(match &entry.weight {
            EncodedWeight::Raw(buffer) => CachedMoeMatrix::Raw(buffer),
            EncodedWeight::Dual(format, owner) => CachedMoeMatrix::Dual(*format, owner),
        })
    }
}
