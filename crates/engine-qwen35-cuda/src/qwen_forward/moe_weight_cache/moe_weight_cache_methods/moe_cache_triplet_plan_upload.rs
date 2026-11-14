//! Triplet access to the MMQ weights: plans a gate/up/down request, fills only what is missing under room and slot
//! admission, uploads whole triplets and publishes them after driver completion with no fallible step after the
//! first insert. A full hit allocates and uploads nothing.

use super::{
    BoundExpert, EncodedWeight, Entry, Error, MmqFormat, MmqWeights, ModelBinding, MoeExpertSelection,
    MoeExpertWeights, MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, Result, WORKING_RESERVE, binding_error,
    driver_error, integer_iq3_triplet, original_mmq_triplet, room_fits,
};

const TRIPLET_ROLES: [MoeMatrixRole; 3] = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];

/// The cache totals a published triplet leaves behind: bytes held in the main set, the next LRU age and the bytes read
/// from the source to produce it.
struct TripletAccounting {
    main_bytes: usize,
    next_age: u64,
    read_bytes: usize,
}

/// The Gate/Up/Down identity of one requested triplet and how much of it is missing from the cache.
struct TripletPlan {
    keys: [MoeWeightDescriptor; 3],
    formats: [MmqFormat; 3],
    charges: [usize; 3],
    missing: usize,
    extra: usize,
}

impl<'ctx> MoeWeightCache<'ctx> {
    // Only the explicit integer candidate uses the closed three-weight fill.
    // Every requested owner stays resident while missing roles are admitted.
    pub(in super::super) fn with_integer_mmq_triplet<T>(
        &mut self,
        expert: BoundExpert<'_>,
        original_prompt: bool,
        execute: impl FnOnce(&MmqWeights<'ctx>, &MmqWeights<'ctx>, &MmqWeights<'ctx>) -> Result<T>,
    ) -> Result<T> {
        let BoundExpert { binding, weights, selection } = expert;
        self.validate(binding, self.context)?;
        let plan = self.triplet_plan(binding, weights, selection, original_prompt)?;
        let next_age = self.triplet_admit(&plan)?;
        self.triplet_fill(expert, original_prompt, &plan, next_age)?;
        self.triplet_note_hits(&plan);
        self.validate(binding, self.context)?;
        let [gate, up, down] = self.triplet_owners(&plan.keys)?;
        execute(gate, up, down)
    }

    fn triplet_fill(
        &mut self,
        expert: BoundExpert<'_>,
        original_prompt: bool,
        plan: &TripletPlan,
        next_age: u64,
    ) -> Result<()> {
        let BoundExpert { binding, weights, selection } = expert;
        match plan.missing {
            3 => self.triplet_full_miss(expert, original_prompt, plan, next_age),
            0 => self.triplet_hit(plan, next_age),
            _ => self.triplet_partial(binding, weights, selection, plan),
        }
    }

    fn triplet_owners(&self, keys: &[MoeWeightDescriptor; 3]) -> Result<[&MmqWeights<'ctx>; 3]> {
        Ok([self.mmq_owner(&keys[0])?, self.mmq_owner(&keys[1])?, self.mmq_owner(&keys[2])?])
    }

    /// Profile requests, then room and main slots for whatever is missing; returns the age after the triplet.
    fn triplet_admit(&mut self, plan: &TripletPlan) -> Result<u64> {
        if plan.missing == 0 || plan.missing == 3 {
            for key in plan.keys {
                self.note_profile_request(key, plan.missing == 0);
            }
        }
        let next_age = self.age.checked_add(3).ok_or(Error::Overflow)?;
        if plan.missing != 0 {
            self.room_protected(plan.extra, &plan.keys)?;
            self.reserve_main(plan.missing)?;
        }
        Ok(next_age)
    }

    fn triplet_note_hits(&mut self, plan: &TripletPlan) {
        if plan.missing == 0 {
            for key in plan.keys {
                self.note_permanent_hit(key);
            }
        }
        #[cfg(test)]
        self.note_triplet_witness(plan.missing);
    }

    fn triplet_plan(
        &self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        original_prompt: bool,
    ) -> Result<TripletPlan> {
        let roles = TRIPLET_ROLES;
        let keys = [
            binding.moe_weight_descriptor(weights, selection, roles[0]).map_err(binding_error)?,
            binding.moe_weight_descriptor(weights, selection, roles[1]).map_err(binding_error)?,
            binding.moe_weight_descriptor(weights, selection, roles[2]).map_err(binding_error)?,
        ];
        let layouts = [self.layout_of(keys[0])?, self.layout_of(keys[1])?, self.layout_of(keys[2])?];
        let formats = layouts.map(|(format, _)| format);
        let charges = layouts.map(|(_, charge)| charge);
        let (missing, extra) = self.triplet_missing(&keys, charges)?;
        self.check_triplet(&keys, original_prompt)?;
        Ok(TripletPlan { keys, formats, charges, missing, extra })
    }

    fn layout_of(&self, key: MoeWeightDescriptor) -> Result<(MmqFormat, usize)> {
        self.weight_layout(key)?.ok_or(Error::InvalidDimension)
    }

    fn check_triplet(&self, keys: &[MoeWeightDescriptor; 3], original_prompt: bool) -> Result<()> {
        if !(if original_prompt { original_mmq_triplet(keys)? } else { integer_iq3_triplet(keys)? }) {
            return Err(Error::InvalidDimension);
        }
        if keys.iter().any(|key| self.is_pinned(*key) && !self.main.contains_key(key)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// How many of the three owners are absent and the bytes they would add; resident owners must match their charge.
    fn triplet_missing(&self, keys: &[MoeWeightDescriptor; 3], charges: [usize; 3]) -> Result<(usize, usize)> {
        let (mut missing, mut extra) = (0usize, 0usize);
        for (key, charged) in keys.iter().zip(charges) {
            if !self.main.contains_key(key) {
                missing += 1;
                extra = extra.checked_add(charged).ok_or(Error::Overflow)?;
            } else if self.mmq_owner(key)?.allocated_bytes() != charged {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok((missing, extra))
    }

    fn triplet_ages(&self, plan: &TripletPlan, next_age: u64) -> [(MoeWeightDescriptor, u64); 3] {
        [(plan.keys[0], self.age + 1), (plan.keys[1], self.age + 2), (plan.keys[2], next_age)]
    }

    fn triplet_full_miss(
        &mut self,
        expert: BoundExpert<'_>,
        original_prompt: bool,
        plan: &TripletPlan,
        next_age: u64,
    ) -> Result<()> {
        let BoundExpert { binding, weights, selection } = expert;
        let update = self.prepare_lru_updates(&self.triplet_ages(plan, next_age))?;
        // Read actual bound spans before any upload. The driver owns its
        // padded staging until all attempted copies have completed.
        let (raw, read_bytes) = read_triplet(binding, weights, selection, &plan.keys)?;
        let main_bytes = self.main_bytes.checked_add(plan.extra).ok_or(Error::Overflow)?;
        let owners = self.upload_triplet(original_prompt, plan, &raw)?;
        if owners.iter().zip(&plan.charges).any(|(owner, &charge)| owner.allocated_bytes() != charge) {
            self.close_triplet_owners(owners);
            return Err(Error::IdentityMismatch);
        }
        if let Err(primary) = self.commit_lru_updates(update, 3) {
            self.close_triplet_owners(owners);
            return Err(primary);
        }
        self.publish_triplet(plan, owners, TripletAccounting { main_bytes, next_age, read_bytes });
        Ok(())
    }

    fn upload_triplet(
        &mut self,
        original_prompt: bool,
        plan: &TripletPlan,
        raw: &[Box<[u8]>; 3],
    ) -> Result<[MmqWeights<'ctx>; 3]> {
        let context = self.context;
        let inputs: [&[u8]; 3] = [&raw[0], &raw[1], &raw[2]];
        let uploaded = if original_prompt {
            context.mmq_original_weight_triplet(plan.formats, inputs)
        } else {
            context.mmq_weight_triplet(plan.formats, inputs)
        };
        uploaded.map_err(|error| {
            if context.is_poisoned() {
                self.failed.set(true);
            }
            driver_error(error)
        })
    }

    fn close_triplet_owners(&mut self, owners: [MmqWeights<'ctx>; 3]) {
        for owner in owners.into_iter().rev() {
            if owner.close().is_err() {
                self.failed.set(true);
            }
        }
    }

    /// No fallible allocation/validation follows the first insertion.
    /// Publish the complete triplet only after driver completion.
    fn publish_triplet(&mut self, plan: &TripletPlan, owners: [MmqWeights<'ctx>; 3], accounting: TripletAccounting) {
        let TripletAccounting { main_bytes, next_age, read_bytes } = accounting;
        for (index, owner) in owners.into_iter().enumerate() {
            let weight = EncodedWeight::Dual(plan.formats[index], owner);
            let age = self.age + index as u64 + 1;
            self.main.insert(plan.keys[index], Entry { weight, charged_bytes: plan.charges[index], age });
        }
        self.main_bytes = main_bytes;
        self.age = next_age;
        self.counters.misses = self.counters.misses.saturating_add(3);
        self.counters.read_bytes = self.counters.read_bytes.saturating_add(read_bytes as u64);
        self.counters.upload_bytes = self.counters.upload_bytes.saturating_add(plan.extra as u64);
        for (key, charge) in plan.keys.into_iter().zip(plan.charges) {
            self.note_permanent_fill(key, key.bytes, charge);
        }
    }

    /// Admission is not a reservation against other GPU actors. Every later physical-room query protects all
    /// requested roles again.
    fn triplet_partial(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        plan: &TripletPlan,
    ) -> Result<()> {
        for (role, key) in TRIPLET_ROLES.into_iter().zip(&plan.keys) {
            let _ = self.main_entry_protected(*key, &plan.keys, || {
                let block = binding
                    .moe_expert_block(
                        weights,
                        selection,
                        role,
                        crate::model_binding::qwen4exp_input::MoeRows { first: 0, count: key.rows },
                    )
                    .map_err(binding_error)?;
                Ok(block.into_bytes())
            })?;
        }
        Ok(())
    }

    /// A complete resident hit allocates/uploads nothing, so it needs no physical-memory query or new admission
    /// reservation.
    fn triplet_hit(&mut self, plan: &TripletPlan, next_age: u64) -> Result<()> {
        let update = self.prepare_lru_updates(&self.triplet_ages(plan, next_age))?;
        self.commit_lru_updates(update, 3)?;
        for (index, key) in plan.keys.iter().enumerate() {
            let entry = self.main.get_mut(key).ok_or(Error::IdentityMismatch)?;
            entry.age = self.age + index as u64 + 1;
        }
        self.age = next_age;
        self.counters.hits = self.counters.hits.saturating_add(3);
        Ok(())
    }

    #[cfg(test)]
    fn note_triplet_witness(&self, missing: usize) {
        let (full, mixed, hit) = self.mmq_triplet_witness.get();
        self.mmq_triplet_witness.set(match missing {
            3 => (full.saturating_add(1), mixed, hit),
            0 => (full, mixed, hit.saturating_add(1)),
            _ => (full, mixed.saturating_add(1), hit),
        });
    }

    #[cfg(test)]
    pub(in super::super::super) fn test_mmq_triplet_witness(&self) -> (u64, u64, u64) {
        self.mmq_triplet_witness.get()
    }

    pub(in super::super) fn room_protected(&mut self, extra: usize, protected: &[MoeWeightDescriptor]) -> Result<()> {
        loop {
            let (free, _) = self.context.memory_info().map_err(driver_error)?;
            let physical_room = extra.checked_add(WORKING_RESERVE).is_some_and(|n| n <= free);
            if physical_room
                && room_fits(self.context.allocated_bytes(), self.context.budget_bytes(), self.main_bytes, extra)
            {
                return Ok(());
            }
            let key = self.eviction_key(protected)?;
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
    pub(in super::super) fn mmq_owner(&self, key: &MoeWeightDescriptor) -> Result<&MmqWeights<'ctx>> {
        match &self.main.get(key).ok_or(Error::IdentityMismatch)?.weight {
            EncodedWeight::Dual(_, owner) => Ok(owner),
            EncodedWeight::Raw(_) => Err(Error::IdentityMismatch),
        }
    }
}

/// The raw encoded bytes of the three requested matrices and their total size.
fn read_triplet(
    binding: &ModelBinding,
    weights: &MoeExpertWeights,
    selection: MoeExpertSelection,
    keys: &[MoeWeightDescriptor; 3],
) -> Result<([Box<[u8]>; 3], usize)> {
    let mut raw: [Box<[u8]>; 3] = std::array::from_fn(|_| Box::default());
    let mut read_bytes = 0usize;
    for (index, (role, key)) in TRIPLET_ROLES.into_iter().zip(keys).enumerate() {
        let block = binding
            .moe_expert_block(
                weights,
                selection,
                role,
                crate::model_binding::qwen4exp_input::MoeRows { first: 0, count: key.rows },
            )
            .map_err(binding_error)?;
        if block.bytes().len() != key.bytes {
            return Err(Error::InvalidDimension);
        }
        raw[index] = block.into_bytes();
        read_bytes = read_bytes.checked_add(key.bytes).ok_or(Error::Overflow)?;
    }
    Ok((raw, read_bytes))
}
