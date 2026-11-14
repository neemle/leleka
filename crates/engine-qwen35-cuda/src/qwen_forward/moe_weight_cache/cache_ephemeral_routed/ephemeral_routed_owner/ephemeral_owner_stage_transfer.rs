//! Staging side of the ephemeral routed owner: admit a triplet against the host and device limits, read its three
//! blocks from the routed source, detach the host payloads and enqueue one owned copy into an idle slot. Also polls
//! and waits for that copy and installs the finished buffers, so a slot is Completed only once all roles landed.

use super::{
    Buffers, Cell, DeviceBuffer, EphemeralRoutedOwner, Error, HOST_LIMIT, ModelBinding, MoeExpertBlock,
    MoeRoutedSourceScope, MoeWeightDescriptor, OwnedCopyPoll, ROLES, Result, Slot, TripletLoanRequest, binding_error,
    close_buffers, combine, driver_error, healthy_cancel,
};

/// Host payloads taken out of the source blocks, with the pair vector reserved for the copy.
struct DetachedPayloads<'ctx> {
    pairs: Vec<(DeviceBuffer<'ctx>, Vec<u8>)>,
    bytes: [Option<Vec<u8>>; 3],
    host_bytes: usize,
}

impl<'ctx> EphemeralRoutedOwner<'ctx> {
    pub(in super::super) fn stage_inner(
        &mut self,
        slot: usize,
        binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        member: usize,
    ) -> Result<()> {
        self.validate_slot(binding, slot)?;
        let keys = Self::keys(binding, source, member)?;
        let pair_metadata = self.admit_stage(slot, &keys)?;
        self.install_idle_buffers(slot, &keys)?;
        let mut blocks = self.read_stage_blocks(source, member, &keys, pair_metadata)?;
        let detached = Self::detach_payloads(&mut blocks)?;
        if self.host_bytes()?.checked_add(detached.host_bytes).ok_or(Error::Overflow)? > HOST_LIMIT {
            return Err(Error::InputAllocation);
        }
        self.enqueue_stage(slot, keys, detached)
    }
    fn fixed_preparation() -> usize {
        std::mem::size_of::<[Option<MoeExpertBlock>; 3]>()
            + std::mem::size_of::<[Option<Vec<u8>>; 3]>()
            + std::mem::size_of::<Vec<(DeviceBuffer<'ctx>, Vec<u8>)>>()
            + std::mem::size_of::<[MoeWeightDescriptor; 3]>()
    }
    /// Key extents, slot state and the host peak; returns the pair metadata bytes.
    fn admit_stage(&self, slot: usize, keys: &[MoeWeightDescriptor; 3]) -> Result<usize> {
        for (key, &maximum) in keys.iter().zip(&self.maximum) {
            if key.bytes > maximum {
                return Err(Error::InputAllocation);
            }
        }
        if !matches!(self.slots[slot], Slot::Idle { .. }) {
            return Err(Error::IdentityMismatch);
        }
        let raw = keys.iter().try_fold(0usize, |n, k| n.checked_add(k.bytes).ok_or(Error::Overflow))?;
        // The complete current role Boxes, any transient read/copy and all old
        // pending Vec capacities coexist. No assumption that payload==capacity.
        let pair_metadata = 3usize
            .checked_mul(std::mem::size_of::<(DeviceBuffer<'ctx>, Vec<u8>)>())
            .and_then(|n| n.checked_add(Self::fixed_preparation()))
            .ok_or(Error::Overflow)?;
        let peak = self
            .host_bytes()?
            .checked_add(raw.checked_mul(2).ok_or(Error::Overflow)?)
            .and_then(|n| n.checked_add(pair_metadata))
            .ok_or(Error::Overflow)?;
        if peak > HOST_LIMIT {
            return Err(Error::InputAllocation);
        }
        Ok(pair_metadata)
    }
    /// Reuses exact-size whole owners, allocates the rest and reinstalls them as Idle.
    fn install_idle_buffers(&mut self, slot: usize, keys: &[MoeWeightDescriptor; 3]) -> Result<()> {
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Idle { layer: _, mut buffers } = previous else {
            return Err(Error::IdentityMismatch);
        };
        let exact = buffers.iter().zip(keys).all(|(b, k)| b.as_ref().is_some_and(|b| b.len() == k.bytes));
        if !exact {
            close_buffers(&mut buffers)?;
        }
        // Exact-size whole owners may be reused after complete overwrite even across layers; never pass padded views.
        let extra = buffers.iter().zip(keys).try_fold(0usize, |n, (buffer, key)| {
            n.checked_add(if buffer.is_none() { key.bytes } else { 0 }).ok_or(Error::Overflow)
        })?;
        Self::room(self.context, extra)?;
        for (buffer, key) in buffers.iter_mut().zip(keys) {
            if buffer.is_none() {
                *buffer = Some(self.context.allocate(key.bytes).map_err(driver_error)?);
            }
        }
        // Install actual owners so any subsequent refusal drains both slots.
        self.slots[slot] = Slot::Idle { layer: Some(keys[0].layer), buffers };
        Ok(())
    }
    fn read_stage_blocks(
        &self,
        source: &mut MoeRoutedSourceScope<'_, '_>,
        member: usize,
        keys: &[MoeWeightDescriptor; 3],
        pair_metadata: usize,
    ) -> Result<[Option<MoeExpertBlock>; 3]> {
        let mut blocks = std::array::from_fn::<_, 3, _>(|_| None);
        let mut retained = self.host_bytes()?.checked_add(pair_metadata).ok_or(Error::Overflow)?;
        for (index, role) in ROLES.into_iter().enumerate() {
            let block = source.block(member, role).map_err(binding_error)?;
            check_block_matches(&block, &keys[index])?;
            retained = retained.checked_add(block.bytes().len()).ok_or(Error::Overflow)?;
            if retained > HOST_LIMIT {
                return Err(Error::InputAllocation);
            }
            blocks[index] = Some(block);
        }
        source.finish().map_err(binding_error)?;
        Ok(blocks)
    }
    fn detach_payloads(blocks: &mut [Option<MoeExpertBlock>; 3]) -> Result<DetachedPayloads<'ctx>> {
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        let actual_metadata = pairs
            .capacity()
            .checked_mul(std::mem::size_of::<(DeviceBuffer<'ctx>, Vec<u8>)>())
            .and_then(|n| n.checked_add(Self::fixed_preparation()))
            .ok_or(Error::Overflow)?;
        let mut host_bytes = actual_metadata;
        let mut bytes: [Option<Vec<u8>>; 3] = std::array::from_fn(|_| None);
        for (destination, block) in bytes.iter_mut().zip(blocks) {
            let payload = block.take().ok_or(Error::IdentityMismatch)?.into_bytes().into_vec();
            host_bytes = host_bytes.checked_add(payload.capacity()).ok_or(Error::Overflow)?;
            *destination = Some(payload);
        }
        Ok(DetachedPayloads { pairs, bytes, host_bytes })
    }
    fn enqueue_stage(
        &mut self,
        slot: usize,
        keys: [MoeWeightDescriptor; 3],
        detached: DetachedPayloads<'ctx>,
    ) -> Result<()> {
        let DetachedPayloads { mut pairs, mut bytes, host_bytes } = detached;
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Idle { mut buffers, .. } = previous else {
            return Err(Error::IdentityMismatch);
        };
        for (buffer, payload) in buffers.iter_mut().zip(&mut bytes) {
            pairs.push((buffer.take().ok_or(Error::IdentityMismatch)?, payload.take().ok_or(Error::IdentityMismatch)?));
        }
        let copy = self.context.copy_owned_batch_async(pairs).map_err(driver_error)?;
        self.slots[slot] = Slot::Pending { keys, copy, host_bytes };
        Ok(())
    }

    pub(in crate::qwen_forward) fn wait(&mut self, slot: usize, binding: &ModelBinding) -> Result<()> {
        let result = if let Some(mapped) = &mut self.mapped {
            mapped.wait(slot, binding)
        } else {
            self.complete(slot, binding, true)
        };
        match result {
            Ok(()) => Ok(()),
            Err(primary) => self.fail(primary),
        }
    }
    /// Polling never exposes destinations; Pending remains the same real owner.
    #[allow(dead_code)] // Scheduler currently uses mandatory actual wait.
    pub(in crate::qwen_forward) fn poll(&mut self, slot: usize, binding: &ModelBinding) -> Result<()> {
        let result = if let Some(mapped) = &mut self.mapped {
            mapped.wait(slot, binding)
        } else {
            self.complete(slot, binding, false)
        };
        match result {
            Ok(()) => Ok(()),
            Err(primary) => self.fail(primary),
        }
    }
    pub(in super::super) fn complete(&mut self, slot: usize, binding: &ModelBinding, wait: bool) -> Result<()> {
        self.validate_slot(binding, slot)?;
        if matches!(self.slots[slot], Slot::Completed { .. }) {
            return Ok(());
        }
        if !matches!(self.slots[slot], Slot::Pending { .. }) {
            return Err(Error::IdentityMismatch);
        }
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Pending { keys, copy, host_bytes } = previous else {
            return Err(Error::IdentityMismatch);
        };
        let observed = if wait {
            OwnedCopyPoll::Complete(copy.wait().map_err(driver_error)?)
        } else {
            copy.poll().map_err(driver_error)?
        };
        match observed {
            OwnedCopyPoll::Pending(copy) => self.slots[slot] = Slot::Pending { keys, copy, host_bytes },
            OwnedCopyPoll::Complete(receipt) => self.install_completed(slot, keys, receipt)?,
        }
        Ok(())
    }

    fn install_completed(
        &mut self,
        slot: usize,
        keys: [MoeWeightDescriptor; 3],
        receipt: leleka_cuda_driver::CompletedOwnedCopy<'ctx>,
    ) -> Result<()> {
        if receipt.len() != 3 {
            return Err(Error::IdentityMismatch);
        }
        let (buffers, valid) = Self::unpack_pairs(receipt.into_pairs(), &keys);
        self.slots[slot] = Slot::Completed { keys, buffers };
        if !valid {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Takes the whole destination buffers out of a finished copy and drops the staging payloads.
    pub(in super::super) fn unpack_pairs(
        mut pairs: leleka_cuda_driver::OwnedCopyPairs<'ctx>,
        keys: &[MoeWeightDescriptor; 3],
    ) -> (Buffers<'ctx>, bool) {
        let mut buffers = std::array::from_fn(|_| None);
        let mut valid = true;
        for (index, destination) in buffers.iter_mut().enumerate() {
            if let Some((buffer, payload)) = pairs[index].take() {
                valid &= buffer.len() == keys[index].bytes && payload.len() == keys[index].bytes;
                *destination = Some(buffer);
                drop(payload); // Actual event + unregister completed.
            } else {
                valid = false;
            }
        }
        valid &= !pairs.iter().any(Option::is_some);
        (buffers, valid)
    }

    /// Fresh source equality and explicit callback finish are required even though bytes completed.
    /// Caller retains real current-row/txn/origin/cancel/packet checks; these
    /// buffers are temporary execution owners, never adaptive cache hits.
    pub(in crate::qwen_forward) fn with_triplet<'source, 'group, T>(
        &mut self,
        request: TripletLoanRequest<'_>,
        source: &mut MoeRoutedSourceScope<'source, 'group>,
        cancel_observed: &Cell<bool>,
        consume: impl FnOnce(
            [&DeviceBuffer<'ctx>; 3],
            [MoeWeightDescriptor; 3],
            &mut MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        let result = if let Some(mapped) = &mut self.mapped {
            mapped.with_triplet(request, source, consume)
        } else {
            self.with_triplet_inner(request, source, consume)
        };
        #[cfg(test)]
        if self.mapped.is_some() && result.is_ok() {
            self.completed_loans = self.completed_loans.checked_add(1).ok_or(Error::Overflow)?;
        }
        self.settle_loan(result, cancel_observed)
    }
    fn settle_loan<T>(&mut self, result: Result<T>, cancel_observed: &Cell<bool>) -> Result<T> {
        match result {
            Ok(value) => Ok(value),
            // Healthy cancellation: the loaned slot is already back to Idle with its whole
            // buffers (the callback only read them). Drain BOTH genuine event copies so
            // the other slot can be reused, keep the owner healthy and return the cancel
            // error first. A drain failure still fails the owner (drain -> fail).
            Err(primary) if self.is_healthy_cancel(&primary, cancel_observed.get()) => {
                combine(Err(primary), self.drain())
            }
            Err(primary) => self.fail(primary),
        }
    }
    /// Only a cancellation the caller actually observed through its cancelled closure during this
    /// loan, with the executor's cancel code, on an owner that is neither failed nor under a
    /// poisoned Context. Every other callback error (identity, finite, CUDA, binding) stays fatal.
    pub(in super::super) fn is_healthy_cancel(&self, error: &Error, observed: bool) -> bool {
        healthy_cancel(error, observed, self.failed, self.context.is_poisoned())
    }
}
fn check_block_matches(block: &MoeExpertBlock, key: &MoeWeightDescriptor) -> Result<()> {
    if block.bytes().len() != key.bytes || block.rows() != key.rows || block.columns() != key.columns {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
