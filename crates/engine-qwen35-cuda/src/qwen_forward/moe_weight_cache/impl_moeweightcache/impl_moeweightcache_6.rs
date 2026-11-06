//! Moved out of the parent module by STRA-338: impl MoeWeightCache (6).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MoeWeightCache<'ctx> {

    // Only the explicit integer candidate uses the closed three-weight fill.
    // Every requested owner stays resident while missing roles are admitted.
    pub(in super::super) fn with_integer_mmq_triplet<T>(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        original_prompt: bool,
        execute: impl FnOnce(&MmqWeights<'ctx>, &MmqWeights<'ctx>, &MmqWeights<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, self.context)?;
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding
                .moe_weight_descriptor(weights, selection, roles[0])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, selection, roles[1])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, selection, roles[2])
                .map_err(binding_error)?,
        ];
        let layouts = [
            self.weight_layout(keys[0])?.ok_or(Error::InvalidDimension)?,
            self.weight_layout(keys[1])?.ok_or(Error::InvalidDimension)?,
            self.weight_layout(keys[2])?.ok_or(Error::InvalidDimension)?,
        ];
        let formats = layouts.map(|(format, _)| format);
        let charges = layouts.map(|(_, charge)| charge);
        let mut missing = 0usize;
        let mut extra = 0usize;
        for (key, charged) in keys.iter().zip(charges) {
            if !self.main.contains_key(key) {
                missing += 1;
                extra = extra.checked_add(charged).ok_or(Error::Overflow)?;
            } else {
                let owner = self.mmq_owner(key)?;
                if owner.allocated_bytes() != charged {
                    return Err(Error::IdentityMismatch);
                }
            }
        }
        if !(if original_prompt { original_mmq_triplet(&keys)? } else { integer_iq3_triplet(&keys)? }) {
            return Err(Error::InvalidDimension);
        }
        if keys
            .iter()
            .any(|key| self.is_pinned(*key) && !self.main.contains_key(key))
        {
            return Err(Error::IdentityMismatch);
        }
        if missing == 0 || missing == 3 {
            for key in keys {
                self.note_profile_request(key, missing == 0);
            }
        }
        let next_age = self.age.checked_add(3).ok_or(Error::Overflow)?;
        if missing != 0 {
            self.room_protected(extra, &keys)?;
            self.reserve_main(missing)?;
        }
        if missing == 3 {
            let update = self.prepare_lru_updates(&[
                (keys[0], self.age + 1),
                (keys[1], self.age + 2),
                (keys[2], next_age),
            ])?;
            // Read actual bound spans before any upload. The driver owns its
            // padded staging until all attempted copies have completed.
            let mut raw: [Box<[u8]>; 3] = std::array::from_fn(|_| Box::default());
            let mut read_bytes = 0usize;
            for (index, (role, key)) in roles.into_iter().zip(&keys).enumerate() {
                let block = binding
                    .moe_expert_block(weights, selection, role, 0, key.rows)
                    .map_err(binding_error)?;
                if block.bytes().len() != key.bytes {
                    return Err(Error::InvalidDimension);
                }
                raw[index] = block.into_bytes();
                read_bytes = read_bytes.checked_add(key.bytes).ok_or(Error::Overflow)?;
            }
            let main_bytes = self.main_bytes.checked_add(extra).ok_or(Error::Overflow)?;
            let context = self.context;
            let uploaded = if original_prompt {
                context.mmq_original_weight_triplet(formats, [&raw[0], &raw[1], &raw[2]])
            } else {
                context.mmq_weight_triplet(formats, [&raw[0], &raw[1], &raw[2]])
            };
            let owners = match uploaded {
                Ok(owners) => owners,
                Err(error) => {
                    if context.is_poisoned() {
                        self.failed.set(true);
                    }
                    return Err(driver_error(error));
                }
            };
            if owners
                .iter()
                .zip(&charges)
                .any(|(owner, &charge)| owner.allocated_bytes() != charge)
            {
                for owner in owners.into_iter().rev() {
                    if owner.close().is_err() {
                        self.failed.set(true);
                    }
                }
                return Err(Error::IdentityMismatch);
            }
            if let Err(primary) = self.commit_lru_updates(update, 3) {
                for owner in owners.into_iter().rev() {
                    if owner.close().is_err() {
                        self.failed.set(true);
                    }
                }
                return Err(primary);
            }
            // No fallible allocation/validation follows the first insertion.
            // Publish the complete triplet only after driver completion.
            for (index, owner) in owners.into_iter().enumerate() {
                self.main.insert(
                    keys[index],
                    Entry {
                        weight: EncodedWeight::Dual(formats[index], owner),
                        charged_bytes: charges[index],
                        age: self.age + index as u64 + 1,
                    },
                );
            }
            self.main_bytes = main_bytes;
            self.age = next_age;
            self.counters.misses = self.counters.misses.saturating_add(3);
            self.counters.read_bytes = self.counters.read_bytes.saturating_add(read_bytes as u64);
            self.counters.upload_bytes = self.counters.upload_bytes.saturating_add(extra as u64);
            for (key, charge) in keys.into_iter().zip(charges) {
                self.note_permanent_fill(key, key.bytes, charge);
            }
        } else if missing != 0 {
            // Admission is not a reservation against other GPU actors. Every
            // later physical-room query protects all requested roles again.
            for (role, key) in roles.into_iter().zip(&keys) {
                let _ = self.main_entry_protected(*key, &keys, || {
                    let block = binding
                        .moe_expert_block(weights, selection, role, 0, key.rows)
                        .map_err(binding_error)?;
                    Ok(block.into_bytes())
                })?;
            }
        } else {
            // A complete resident hit allocates/uploads nothing, so it needs
            // no physical-memory query or new admission reservation.
            let update = self.prepare_lru_updates(&[
                (keys[0], self.age + 1),
                (keys[1], self.age + 2),
                (keys[2], next_age),
            ])?;
            self.commit_lru_updates(update, 3)?;
            for (index, key) in keys.iter().enumerate() {
                let entry = self.main.get_mut(key).ok_or(Error::IdentityMismatch)?;
                entry.age = self.age + index as u64 + 1;
            }
            self.age = next_age;
            self.counters.hits = self.counters.hits.saturating_add(3);
        }
        if missing == 0 {
            for key in keys {
                self.note_permanent_hit(key);
            }
        }
        #[cfg(test)]
        {
            let (full, mixed, hit) = self.mmq_triplet_witness.get();
            self.mmq_triplet_witness.set(match missing {
                3 => (full.saturating_add(1), mixed, hit),
                0 => (full, mixed, hit.saturating_add(1)),
                _ => (full, mixed.saturating_add(1), hit),
            });
        }
        self.validate(binding, self.context)?;
        execute(
            self.mmq_owner(&keys[0])?,
            self.mmq_owner(&keys[1])?,
            self.mmq_owner(&keys[2])?,
        )
    }

    #[cfg(test)]
    pub(in super::super::super) fn test_mmq_triplet_witness(&self) -> (u64, u64, u64) {
        self.mmq_triplet_witness.get()
    }

    pub(in super::super) fn room_protected(&mut self, extra: usize, protected: &[MoeWeightDescriptor]) -> Result<()> {
        loop {
            let (free, _) = self.context.memory_info().map_err(driver_error)?;
            let physical_room = extra
                .checked_add(WORKING_RESERVE)
                .is_some_and(|n| n <= free);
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
            let key = self.eviction_key(protected)?;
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
    pub(in super::super) fn mmq_owner(&self, key: &MoeWeightDescriptor) -> Result<&MmqWeights<'ctx>> {
        match &self.main.get(key).ok_or(Error::IdentityMismatch)?.weight {
            EncodedWeight::Dual(_, owner) => Ok(owner),
            EncodedWeight::Raw(_) => Err(Error::IdentityMismatch),
        }
    }
}
