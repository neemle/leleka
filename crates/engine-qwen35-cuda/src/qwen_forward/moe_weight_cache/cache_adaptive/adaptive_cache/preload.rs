//! Slot preload phases of the adaptive cache: reservation, per-role admission and upload.

use super::{
    ADAPT_SWAPS, AdaptiveCache, AdaptivePolicy, DeviceBuffer, Error, HOST_CAP, ModelBinding, MoeWeightDescriptor,
    Reserved, Result, Transfer, UploadReserve, WORKING_RESERVE, binding_error, driver_error, reserve,
};

impl<'ctx> AdaptiveCache<'ctx> {
    pub(super) fn reserve_owners(policy: &AdaptivePolicy, external_metadata: usize) -> Result<Reserved<'ctx>> {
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
        Ok(Reserved { buffers, transfers })
    }
    pub(super) fn preload_slots(&mut self, binding: &ModelBinding, reserve: UploadReserve) -> Result<()> {
        for slot in 0..self.buffers.len() {
            let keys = self.policy.slots[slot].keys;
            self.revalidate_keys(binding, keys)?;
            let mut loaded: [Option<DeviceBuffer<'ctx>>; 3] = std::array::from_fn(|_| None);
            if let Err(primary) = self.load_slot(binding, keys, reserve, &mut loaded) {
                for buffer in loaded.into_iter().rev().flatten() {
                    if buffer.release().is_err() {
                        self.failed = true;
                    }
                }
                return Err(primary);
            }
            self.buffers[slot] = Some(loaded.map(Option::unwrap));
        }
        self.validate(binding)
    }
    pub(super) fn load_slot(
        &mut self,
        binding: &ModelBinding,
        keys: [MoeWeightDescriptor; 3],
        reserve: UploadReserve,
        loaded: &mut [Option<DeviceBuffer<'ctx>>; 3],
    ) -> Result<()> {
        for (role, key) in keys.iter().copied().enumerate() {
            self.admit_role_upload(&keys[role..], reserve)?;
            loaded[role] = Some(self.upload_role(binding, key)?);
            self.uploads = self.uploads.checked_add(key.bytes as u64).ok_or(Error::Overflow)?;
        }
        Ok(())
    }
    /// Future whole slot plus fixed spill is never credited as already free.
    /// Actual typed/physical snapshots each role.
    pub(super) fn admit_role_upload(
        &self,
        remaining_keys: &[MoeWeightDescriptor],
        reserve: UploadReserve,
    ) -> Result<()> {
        let UploadReserve { spill_reserve, shared_bytes } = reserve;
        let context = self.context;
        let remaining = remaining_keys.iter().try_fold(0usize, |n, k| n.checked_add(k.bytes).ok_or(Error::Overflow))?;
        let required =
            remaining.checked_add(spill_reserve).and_then(|n| n.checked_add(WORKING_RESERVE)).ok_or(Error::Overflow)?;
        let (free, _) = context.memory_info().map_err(driver_error)?;
        if required > free
            || context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget_bytes())
            || shared_bytes
                .checked_add(self.policy.charged_bytes())
                .and_then(|n| n.checked_add(spill_reserve))
                .is_none_or(|n| n > super::super::super::MAIN_LIMIT)
        {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }
    pub(super) fn upload_role(
        &mut self,
        binding: &ModelBinding,
        key: MoeWeightDescriptor,
    ) -> Result<DeviceBuffer<'ctx>> {
        let raw = binding.moe_preload_block(key).map_err(binding_error)?;
        if raw.len() != key.bytes {
            return Err(Error::InvalidDimension);
        }
        let mut buffer = self.context.allocate(key.bytes).map_err(driver_error)?;
        if let Err(primary) = buffer.copy_from(&raw).map_err(driver_error) {
            if buffer.release().is_err() {
                self.failed = true;
            }
            return Err(primary);
        }
        Ok(buffer)
    }
}
