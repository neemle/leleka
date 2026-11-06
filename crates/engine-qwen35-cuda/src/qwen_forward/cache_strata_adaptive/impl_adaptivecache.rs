//! Moved out of the parent module by STRA-338: impl AdaptiveCache.

#[allow(unused_imports)]
use super::*;

impl<'ctx> AdaptiveCache<'ctx> {
    pub(in super::super) fn preload(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        profile: &RankedProfile,
        template: [[MoeWeightDescriptor; 3]; LAYERS],
        limits: ProfileLimits,
        shared_bytes: usize,
        external_metadata: usize,
    ) -> Result<Self> {
        let largest = template.iter().try_fold(0usize, |max, keys| Ok::<_, Error>(max.max(blob_bytes(keys)?)))?;
        let spill_reserve = limits.window_spill.checked_add(largest).ok_or(Error::Overflow)?;
        let policy = AdaptivePolicy::new(profile, template, limits)?;
        let mut buffers = reserve(policy.initial_slots().len())?;
        buffers.resize_with(policy.initial_slots().len(), || None);
        let transfers = reserve(ADAPT_SWAPS)?;
        let metadata = policy
            .metadata_bytes()
            .checked_add(buffers.capacity() * std::mem::size_of::<Option<[DeviceBuffer<'ctx>; 3]>>())
            .and_then(|n| n.checked_add(transfers.capacity() * std::mem::size_of::<Transfer<'ctx>>()))
            .and_then(|n| n.checked_add(external_metadata))
            .ok_or(Error::Overflow)?;
        if metadata > HOST_CAP {
            return Err(Error::InputAllocation);
        }
        let mut owner = Self {
            binding: binding.identity(),
            context,
            policy,
            buffers,
            transfers,
            failed: false,
            uploads: 0,
            swaps: 0,
            swap_uploads: 0,
            occurrences: 0,
            hits: 0,
            misses: 0,
        };
        let operation = (|| {
            for slot in 0..owner.buffers.len() {
                let keys = owner.policy.slots[slot].keys;
                owner.revalidate_keys(binding, keys)?;
                let mut loaded: [Option<DeviceBuffer<'ctx>>; 3] = std::array::from_fn(|_| None);
                let load = (|| {
                    for (role, key) in keys.iter().copied().enumerate() {
                        // Future whole slot plus fixed spill is never credited as
                        // already free. Actual typed/physical snapshots each role.
                        let remaining = keys[role..]
                            .iter()
                            .try_fold(0usize, |n, k| n.checked_add(k.bytes).ok_or(Error::Overflow))?;
                        let required = remaining
                            .checked_add(spill_reserve)
                            .and_then(|n| n.checked_add(WORKING_RESERVE))
                            .ok_or(Error::Overflow)?;
                        let (free, _) = context.memory_info().map_err(driver_error)?;
                        if required > free
                            || context
                                .allocated_bytes()
                                .checked_add(required)
                                .is_none_or(|n| n > context.budget_bytes())
                            || shared_bytes
                                .checked_add(owner.policy.charged_bytes())
                                .and_then(|n| n.checked_add(spill_reserve))
                                .is_none_or(|n| n > super::super::MAIN_LIMIT)
                        {
                            return Err(Error::InputAllocation);
                        }
                        let raw = binding.moe_preload_block(key).map_err(binding_error)?;
                        if raw.len() != key.bytes {
                            return Err(Error::InvalidDimension);
                        }
                        let mut buffer = context.allocate(key.bytes).map_err(driver_error)?;
                        if let Err(primary) = buffer.copy_from(&raw).map_err(driver_error) {
                            if buffer.release().is_err() {
                                owner.failed = true;
                            }
                            return Err(primary);
                        }
                        loaded[role] = Some(buffer);
                        owner.uploads = owner.uploads.checked_add(key.bytes as u64).ok_or(Error::Overflow)?;
                    }
                    Ok(())
                })();
                if let Err(primary) = load {
                    for buffer in loaded.into_iter().rev().flatten() {
                        if buffer.release().is_err() {
                            owner.failed = true;
                        }
                    }
                    return Err(primary);
                }
                owner.buffers[slot] = Some(loaded.map(Option::unwrap));
            }
            owner.validate(binding)
        })();
        if let Err(primary) = operation {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    pub(in super::super) fn validate(&self, binding: &ModelBinding) -> Result<()> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn revalidate_keys(&self, binding: &ModelBinding, keys: [MoeWeightDescriptor; 3]) -> Result<()> {
        self.validate(binding)?;
        for (role, key) in keys.into_iter().enumerate() {
            let actual = binding
                .moe_preload_descriptor(
                    key.layer,
                    key.expert.ok_or(Error::InvalidExpert)?,
                    [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down][role],
                )
                .map_err(binding_error)?;
            if actual != key {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    /// Actual producer-owned selection, observed once per row BEFORE any expert
    /// consumer. Cache hits/matrix-role callbacks must never call this method.
    pub(in super::super) fn observe_row(&mut self, binding: &ModelBinding, weights: &MoeExpertWeights) -> Result<()> {
        self.validate(binding)?;
        let mut ids = [0u32; 10];
        let mut layer = None;
        for (slot, id) in ids.iter_mut().enumerate() {
            let key = binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Routed { slot }, MoeMatrixRole::Gate)
                .map_err(binding_error)?;
            if layer.is_some_and(|old| old != key.layer) {
                return Err(Error::IdentityMismatch);
            }
            layer = Some(key.layer);
            *id = key.expert.ok_or(Error::InvalidExpert)?;
        }
        let layer = layer.ok_or(Error::IdentityMismatch)?;
        let mut hits = 0u64;
        for &expert in &ids {
            hits += u64::from(self.policy.resident_slot(layer, expert)?.is_some());
        }
        let occurrences = self.occurrences.checked_add(10).ok_or(Error::Overflow)?;
        let next_hits = self.hits.checked_add(hits).ok_or(Error::Overflow)?;
        let next_misses = self.misses.checked_add(10 - hits).ok_or(Error::Overflow)?;
        self.policy.observe(layer, &ids)?;
        self.occurrences = occurrences;
        self.hits = next_hits;
        self.misses = next_misses;
        Ok(())
    }
    /// Missing, in-flight incoming, and evicted outgoing are genuine CPU misses.
    /// This does no source read, upload, eviction, or GPU miss fill.
    pub(in super::super) fn matrix(
        &self,
        binding: &ModelBinding,
        key: MoeWeightDescriptor,
    ) -> Result<Option<CachedMoeMatrix<'_, 'ctx>>> {
        self.validate(binding)?;
        let expert = key.expert.ok_or(Error::InvalidExpert)?;
        let Some(slot) = self.policy.resident_slot(key.layer, expert)? else {
            return Ok(None);
        };
        let keys = self.policy.slots[slot].keys;
        if key.role > 2 || keys[key.role as usize] != key {
            return Err(Error::IdentityMismatch);
        }
        let owned = self.buffers[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        let buffer = &owned[key.role as usize];
        if buffer.len() != key.bytes {
            return Err(Error::IdentityMismatch);
        }
        Ok(Some(CachedMoeMatrix::Raw(buffer)))
    }
    /// Same verified-window cadence and decision as source, scheduled after
    /// genuine jointcommit/window storage drop before draft in the Rust actor.
    /// This prevents staging overlapping the admitted512MiB target journal.
    /// No unsafe Send/Sync retrofit.
    /// Dedicated actual copy streams permit overlap after the method returns.
    pub(in super::super) fn completed_window(&mut self, binding: &ModelBinding) -> Result<()> {
        self.validate(binding)?;
        let due = self.policy.rounds.checked_add(1).ok_or(Error::Overflow)? % ADAPT_EVERY == 0;
        self.policy.completed_window()?;
        if !due || !self.transfers.is_empty() {
            return Ok(());
        }
        let selected: [Option<Swap>; ADAPT_SWAPS] = std::array::from_fn(|i| self.policy.ranked.get(i).copied());
        // All staged byte owners are reserved before any enqueue. Full actual
        // finite source checks are maintained; bank retains outgoing source too.
        let mut staged = reserve::<(Swap, Vec<(DeviceBuffer<'ctx>, Vec<u8>)>)>(ADAPT_SWAPS)?;
        let mut swaps_vec = reserve::<Swap>(ADAPT_SWAPS)?;
        let mut staged_bytes = 0usize;
        let preparation = (|| {
            for swap in selected.into_iter().flatten() {
                let keys = self.policy.incoming_keys(swap)?;
                self.revalidate_keys(binding, keys)?;
                staged_bytes = staged_bytes.checked_add(blob_bytes(&keys)?).ok_or(Error::Overflow)?;
                if staged_bytes > 512 * 1024 * 1024 {
                    return Err(Error::InputAllocation);
                }
                let mut raw: [Option<Vec<u8>>; 3] = std::array::from_fn(|_| None);
                for (role, key) in keys.iter().copied().enumerate() {
                    let block = binding.moe_preload_block(key).map_err(binding_error)?;
                    if block.len() != key.bytes {
                        return Err(Error::InvalidDimension);
                    }
                    raw[role] = Some(block.into_vec());
                }
                let mut pairs = reserve(3)?;
                let raw = raw.map(Option::unwrap);
                let owned = self.buffers[swap.slot].take().ok_or(Error::IdentityMismatch)?;
                for (buffer, bytes) in owned.into_iter().zip(raw) {
                    pairs.push((buffer, bytes));
                }
                staged.push((swap, pairs));
                swaps_vec.push(swap);
            }
            Ok(())
        })();
        if let Err(primary) = preparation {
            for (swap, pairs) in staged.drain(..) {
                let mut owned = pairs.into_iter().map(|(buffer, _)| buffer);
                self.buffers[swap.slot] = Some(std::array::from_fn(|_| owned.next().unwrap()));
            }
            return Err(primary);
        }
        if let Err(primary) = self.policy.mark_enqueued(&swaps_vec) {
            self.failed = true;
            for (_, pairs) in staged.drain(..) {
                for (buffer, _) in pairs.into_iter().rev() {
                    let _ = buffer.release();
                }
            }
            return Err(primary);
        }
        let mut primary = None;
        for (swap, pairs) in staged.drain(..) {
            if primary.is_some() {
                for (buffer, _) in pairs.into_iter().rev() {
                    let _ = buffer.release();
                }
                continue;
            }
            match self.context.copy_owned_batch_async(pairs).map_err(driver_error) {
                Ok(pending) => self.transfers.push(Transfer { swap, pending: Some(pending), complete: None }),
                Err(error) => {
                    self.failed = true;
                    primary = Some(error);
                }
            }
        }
        if let Some(primary) = primary {
            return Err(primary);
        }
        Ok(())
    }
    /// Query actual driver events. A completed owner is retained privately until
    /// every transfer in the round completes, matching source's batch event.
    pub(in super::super) fn poll(&mut self, binding: &ModelBinding, wait: bool) -> Result<()> {
        self.validate(binding)?;
        let operation = (|| {
            // Admit every success counter before any incoming publication.
            let next_swaps = self.swaps.checked_add(self.transfers.len() as u64).ok_or(Error::Overflow)?;
            let next_uploads = self.transfers.iter().try_fold(self.swap_uploads, |n, transfer| {
                n.checked_add(self.policy.slots[transfer.swap.slot].bytes as u64).ok_or(Error::Overflow)
            })?;
            for transfer in &mut self.transfers {
                if let Some(pending) = transfer.pending.take() {
                    if wait {
                        transfer.complete = Some(pending.wait().map_err(driver_error)?);
                    } else {
                        match pending.poll().map_err(driver_error)? {
                            OwnedCopyPoll::Pending(owner) => transfer.pending = Some(owner),
                            OwnedCopyPoll::Complete(receipt) => transfer.complete = Some(receipt),
                        }
                    }
                }
            }
            if self.transfers.iter().any(|t| t.complete.is_none()) {
                return Ok(());
            }
            if self.transfers.iter().any(|t| t.complete.as_ref().is_none_or(|receipt| receipt.len() != 3)) {
                return Err(Error::IdentityMismatch);
            }
            for swap in &self.policy.pending {
                if self.policy.resident[cell(swap.layer, swap.incoming)?] != -1
                    || self.policy.resident[cell(swap.layer, swap.outgoing)?] != -1
                    || self.policy.slots[swap.slot].keys[0].expert != Some(swap.outgoing)
                {
                    return Err(Error::IdentityMismatch);
                }
            }
            for transfer in self.transfers.drain(..) {
                let receipt = transfer.complete.ok_or(Error::IdentityMismatch)?;
                if receipt.len() != 3 {
                    for (buffer, _) in receipt.into_pairs().into_iter().flatten() {
                        let _ = buffer.release();
                    }
                    return Err(Error::IdentityMismatch);
                }
                let mut pairs = receipt.into_pairs();
                let buffers = [
                    pairs[0].take().ok_or(Error::IdentityMismatch)?.0,
                    pairs[1].take().ok_or(Error::IdentityMismatch)?.0,
                    pairs[2].take().ok_or(Error::IdentityMismatch)?.0,
                ];
                if buffers
                    .iter()
                    .zip(self.policy.slots[transfer.swap.slot].keys)
                    .any(|(buffer, key)| buffer.len() != key.bytes)
                {
                    for buffer in buffers.into_iter().rev() {
                        let _ = buffer.release();
                    }
                    return Err(Error::IdentityMismatch);
                }
                // Genuine receipt is consumed and whole buffers installed before
                // metadata incoming publication. No fake external Ready bit.
                self.buffers[transfer.swap.slot] = Some(buffers);
                self.policy.publish_completed(0)?;
            }
            self.swaps = next_swaps;
            self.swap_uploads = next_uploads;
            self.validate(binding)
        })();
        if operation.is_err() {
            self.failed = true;
        }
        operation
    }
    pub(in super::super) fn witness(&self, binding: &ModelBinding) -> Result<AdaptiveWitness> {
        self.validate(binding)?;
        Ok(AdaptiveWitness {
            initial_slots: self.buffers.len(),
            resident_slots: self.policy.resident.iter().filter(|s| **s >= 0).count(),
            pending_swaps: self.transfers.len(),
            verified_windows: self.policy.rounds,
            routed_occurrences: self.occurrences,
            resident_occurrences: self.hits,
            cpu_occurrences: self.misses,
            preload_upload_bytes: self.uploads,
            completed_swap_upload_bytes: self.swap_uploads,
            completed_swaps: self.swaps,
            raw_slot_bytes: self.policy.charged_bytes(),
        })
    }
    pub(in super::super) fn charged_bytes(&self) -> usize {
        self.policy.charged_bytes()
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        let mut failed = self.failed;
        for transfer in self.transfers.drain(..) {
            if let Some(pending) = transfer.pending {
                failed |= pending.close().is_err();
            }
            if let Some(complete) = transfer.complete {
                for (buffer, _) in complete.into_pairs().into_iter().flatten() {
                    failed |= buffer.release().is_err();
                }
            }
        }
        for buffers in self.buffers.drain(..).flatten() {
            for buffer in buffers.into_iter().rev() {
                failed |= buffer.release().is_err();
            }
        }
        if failed { Err(Error::CudaExecution) } else { Ok(()) }
    }
}
