//! Moved out of the parent module by STRA-338: impl EphemeralRoutedOwner.

#[allow(unused_imports)]
use super::*;


impl<'ctx> EphemeralRoutedOwner<'ctx> {
    /// Maximum is a sizing prediction from Root's actual 48 descriptor triplets,
    /// never a source capability. All six WHOLE allocations exist before return.
    /// PrefixPlan must observe their actual Context charge; no prediction credit.
    pub(in crate::qwen_forward) fn new(
        binding: &ModelBinding, context: &'ctx Context<'ctx>, maximum: [usize; 3],
    ) -> Result<Self> {
        for (bytes, ceiling) in maximum.into_iter().zip(CLOSED_MAXIMUM) {
            if bytes == 0 || bytes > ceiling || !bytes.is_multiple_of(256) { return Err(Error::InvalidDimension); }
        }
        let total = maximum.into_iter().try_fold(0usize, |n, b| n.checked_add(b).ok_or(Error::Overflow))?
            .checked_mul(SLOTS).ok_or(Error::Overflow)?;
        Self::room(context, total)?;
        let mut owner = Self { binding: binding.identity(), context, maximum,
            slots: std::array::from_fn(|_| empty_slot()), failed: false, mapped: None,
            #[cfg(test)]
            completed_loans: 0,
        };
        let allocation = (|| -> Result<()> {
            for slot in &mut owner.slots {
                let Slot::Idle { buffers, .. } = slot else { return Err(Error::IdentityMismatch); };
                for (destination, &bytes) in buffers.iter_mut().zip(&maximum) {
                    *destination = Some(context.allocate(bytes).map_err(driver_error)?);
                }
            }
            Self::room(context, 0)
        })();
        match allocation { Ok(()) => Ok(owner), Err(primary) => owner.fail(primary) }
    }

    pub(super) fn room(context: &Context<'_>, extra: usize) -> Result<()> {
        let needed = extra.checked_add(RESERVE).ok_or(Error::Overflow)?;
        if context.allocated_bytes().checked_add(needed).ok_or(Error::Overflow)? > context.budget_bytes() {
            return Err(Error::InputAllocation);
        }
        if context.memory_info().map_err(driver_error)?.0 < needed { return Err(Error::InputAllocation); }
        Ok(())
    }
    pub(super) fn validate_slot(&self, binding: &ModelBinding, slot: usize) -> Result<()> {
        if self.failed || self.context.is_poisoned() { return Err(Error::CudaExecution); }
        if slot >= self.slot_count() || !self.binding.matches(&binding.identity()) { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<()> {
        self.validate_slot(binding, 0)?;
        if !std::ptr::eq(self.context, context) { return Err(Error::IdentityMismatch); }
        Ok(())
    }
    pub(in crate::qwen_forward) fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    #[cfg(test)]
    pub(in crate::qwen_forward) fn completed_loans(&self) -> u64 { self.completed_loans }
    pub(super) fn keys(binding: &ModelBinding, source: &MoeRoutedSourceScope<'_, '_>, member: usize)
        -> Result<[MoeWeightDescriptor; 3]>
    {
        source.validate_binding(binding).map_err(binding_error)?;
        let keys = [source.descriptor(member, ROLES[0]).map_err(binding_error)?,
            source.descriptor(member, ROLES[1]).map_err(binding_error)?,
            source.descriptor(member, ROLES[2]).map_err(binding_error)?];
        for (role, key) in keys.iter().enumerate() {
            let shape = if role == 2 { (2560, 640) } else { (640, 2560) };
            if key.layer >= 48 || key.layer != keys[0].layer || key.expert.is_none()
                || key.expert != keys[0].expert || key.expert.is_some_and(|x| x >= 512)
                || key.role as usize != role || (key.rows, key.columns) != shape
                || key.bytes == 0 || !key.bytes.is_multiple_of(256)
                || if role == 2 { !matches!(key.raw_kind, 20 | 42) }
                    else { !matches!(key.raw_kind, 18 | 21 | 22 | 23) }
            { return Err(Error::IdentityMismatch); }
        }
        Ok(keys)
    }
    pub(super) fn host_bytes(&self) -> Result<usize> {
        self.slots.iter().try_fold(std::mem::size_of::<Self>(), |n, slot| {
            n.checked_add(match slot { Slot::Pending { host_bytes, .. } => *host_bytes, _ => 0 })
                .ok_or(Error::Overflow)
        })
    }
    pub(in crate::qwen_forward) fn metadata_bytes(&self) -> usize { std::mem::size_of::<Self>() + self.mapped.as_ref().map_or(0,MappedStage::metadata_bytes) }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        if let Some(mapped) = &self.mapped { return mapped.allocated_bytes(); }
        // Under poison, private driver retention may no longer expose buffers.
        // Preserve the actual whole Context charge as a conservative bound;
        // never claim zero cleanup from an empty opaque pending state.
        if self.context.is_poisoned() { return self.context.allocated_bytes(); }
        // Pending destinations are opaque. Their exact key extents stay charged.
        self.slots.iter().map(|slot| match slot {
            Slot::Pending { keys, .. } => keys.iter().map(|key| key.bytes).sum(),
            Slot::Idle { buffers, .. } | Slot::Completed { buffers, .. } =>
                buffers.iter().flatten().map(DeviceBuffer::len).sum(),
            Slot::InUse => 0,
        }).sum()
    }

    /// Call inside exactly ONE genuine source callback. It finishes that source
    /// before Box->Vec detach/enqueue; caller must return, releasing artifact
    /// RefMut, BEFORE starting CPU preparation for another group.
    pub(in crate::qwen_forward) fn stage(
        &mut self, slot: usize, binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'_, '_>, member: usize,
    ) -> Result<()> {
        let result = if let Some(mapped) = &mut self.mapped {
            mapped.stage(slot,binding,source,member)
        } else { self.stage_inner(slot, binding, source, member) };
        match result { Ok(()) => Ok(()), Err(primary) => self.fail(primary) }
    }
    pub(super) fn stage_inner(&mut self, slot: usize, binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'_, '_>, member: usize) -> Result<()>
    {
        self.validate_slot(binding, slot)?;
        let keys = Self::keys(binding, source, member)?;
        for (key, &maximum) in keys.iter().zip(&self.maximum) {
            if key.bytes > maximum { return Err(Error::InputAllocation); }
        }
        if !matches!(self.slots[slot], Slot::Idle { .. }) { return Err(Error::IdentityMismatch); }
        let raw = keys.iter().try_fold(0usize, |n, k| n.checked_add(k.bytes).ok_or(Error::Overflow))?;
        // The complete current role Boxes, any transient read/copy and all old
        // pending Vec capacities coexist. No assumption that payload==capacity.
        let fixed_preparation = std::mem::size_of::<[Option<MoeExpertBlock>; 3]>()
            + std::mem::size_of::<[Option<Vec<u8>>; 3]>()
            + std::mem::size_of::<Vec<(DeviceBuffer<'ctx>, Vec<u8>)>>()
            + std::mem::size_of::<[MoeWeightDescriptor; 3]>();
        let pair_metadata = 3usize.checked_mul(std::mem::size_of::<(DeviceBuffer<'ctx>, Vec<u8>)>())
            .and_then(|n| n.checked_add(fixed_preparation)).ok_or(Error::Overflow)?;
        let peak = self.host_bytes()?.checked_add(raw.checked_mul(2).ok_or(Error::Overflow)?)
            .and_then(|n| n.checked_add(pair_metadata)).ok_or(Error::Overflow)?;
        if peak > HOST_LIMIT { return Err(Error::InputAllocation); }
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Idle { layer: _, mut buffers } = previous else { return Err(Error::IdentityMismatch); };
        let exact = buffers.iter().zip(&keys).all(|(b, k)| b.as_ref().is_some_and(|b| b.len() == k.bytes));
        if !exact {
            close_buffers(&mut buffers)?;
        }
        // Exact-size whole owners may be reused after complete overwrite even across layers; never pass padded views.
        let extra = buffers.iter().zip(&keys).try_fold(0usize, |n, (buffer, key)| {
            n.checked_add(if buffer.is_none() { key.bytes } else { 0 }).ok_or(Error::Overflow)
        })?;
        Self::room(self.context, extra)?;
        for (buffer, key) in buffers.iter_mut().zip(&keys) {
            if buffer.is_none() { *buffer = Some(self.context.allocate(key.bytes).map_err(driver_error)?); }
        }
        // Install actual owners so any subsequent refusal drains both slots.
        self.slots[slot] = Slot::Idle { layer: Some(keys[0].layer), buffers };
        let mut blocks = std::array::from_fn::<_, 3, _>(|_| None);
        let mut retained = self.host_bytes()?.checked_add(pair_metadata).ok_or(Error::Overflow)?;
        for (index, role) in ROLES.into_iter().enumerate() {
            let block = source.block(member, role).map_err(binding_error)?;
            if block.bytes().len() != keys[index].bytes || block.rows() != keys[index].rows
                || block.columns() != keys[index].columns { return Err(Error::IdentityMismatch); }
            retained = retained.checked_add(block.bytes().len()).ok_or(Error::Overflow)?;
            if retained > HOST_LIMIT { return Err(Error::InputAllocation); }
            blocks[index] = Some(block);
        }
        source.finish().map_err(binding_error)?;
        let mut pairs = Vec::new();
        pairs.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        let actual_metadata = pairs.capacity().checked_mul(std::mem::size_of::<(DeviceBuffer<'ctx>, Vec<u8>)>())
            .and_then(|n| n.checked_add(fixed_preparation)).ok_or(Error::Overflow)?;
        let mut host_bytes = actual_metadata;
        let mut bytes: [Option<Vec<u8>>; 3] = std::array::from_fn(|_| None);
        for (destination, block) in bytes.iter_mut().zip(&mut blocks) {
            let payload = block.take().ok_or(Error::IdentityMismatch)?.into_bytes().into_vec();
            host_bytes = host_bytes.checked_add(payload.capacity()).ok_or(Error::Overflow)?;
            *destination = Some(payload);
        }
        if self.host_bytes()?.checked_add(host_bytes).ok_or(Error::Overflow)? > HOST_LIMIT {
            return Err(Error::InputAllocation);
        }
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Idle { mut buffers, .. } = previous else { return Err(Error::IdentityMismatch); };
        for (buffer, payload) in buffers.iter_mut().zip(&mut bytes) {
            pairs.push((buffer.take().ok_or(Error::IdentityMismatch)?, payload.take().ok_or(Error::IdentityMismatch)?));
        }
        let copy = self.context.copy_owned_batch_async(pairs).map_err(driver_error)?;
        self.slots[slot] = Slot::Pending { keys, copy, host_bytes };
        Ok(())
    }

    pub(in crate::qwen_forward) fn wait(&mut self, slot: usize, binding: &ModelBinding) -> Result<()> {
        let result = if let Some(mapped)=&mut self.mapped {mapped.wait(slot,binding)}
            else {self.complete(slot, binding, true)};
        match result { Ok(()) => Ok(()), Err(primary) => self.fail(primary) }
    }
    /// Polling never exposes destinations; Pending remains the same real owner.
    #[allow(dead_code)] // Scheduler currently uses mandatory actual wait.
    pub(in crate::qwen_forward) fn poll(&mut self, slot: usize, binding: &ModelBinding) -> Result<()> {
        let result = if let Some(mapped)=&mut self.mapped {mapped.wait(slot,binding)}
            else {self.complete(slot, binding, false)};
        match result { Ok(()) => Ok(()), Err(primary) => self.fail(primary) }
    }
    pub(super) fn complete(&mut self, slot: usize, binding: &ModelBinding, wait: bool) -> Result<()> {
        self.validate_slot(binding, slot)?;
        if matches!(self.slots[slot], Slot::Completed { .. }) { return Ok(()); }
        if !matches!(self.slots[slot], Slot::Pending { .. }) { return Err(Error::IdentityMismatch); }
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Pending { keys, copy, host_bytes } = previous else { return Err(Error::IdentityMismatch); };
        let observed = if wait { OwnedCopyPoll::Complete(copy.wait().map_err(driver_error)?) }
            else { copy.poll().map_err(driver_error)? };
        match observed {
            OwnedCopyPoll::Pending(copy) => self.slots[slot] = Slot::Pending { keys, copy, host_bytes },
            OwnedCopyPoll::Complete(receipt) => {
                if receipt.len() != 3 { return Err(Error::IdentityMismatch); }
                let mut pairs = receipt.into_pairs();
                let mut buffers = std::array::from_fn(|_| None);
                let mut validation = Ok(());
                for (index, destination) in buffers.iter_mut().enumerate() {
                    if let Some((buffer, payload)) = pairs[index].take() {
                        if buffer.len() != keys[index].bytes || payload.len() != keys[index].bytes {
                            validation = Err(Error::IdentityMismatch);
                        }
                        *destination = Some(buffer);
                        drop(payload); // Actual event + unregister completed.
                    } else { validation = Err(Error::IdentityMismatch); }
                }
                if pairs.iter().any(Option::is_some) { validation = Err(Error::IdentityMismatch); }
                self.slots[slot] = Slot::Completed { keys, buffers };
                validation?;
            }
        }
        Ok(())
    }

    /// Fresh source equality and explicit callback finish are required even though bytes completed.
    /// Caller retains real current-row/txn/origin/cancel/packet checks; these
    /// buffers are temporary execution owners, never adaptive cache hits.
    pub(in crate::qwen_forward) fn with_triplet<'source, 'group, T>(
        &mut self, slot: usize, binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'source, 'group>, member: usize,
        cancel_observed: &Cell<bool>,
        consume: impl FnOnce([&DeviceBuffer<'ctx>; 3], [MoeWeightDescriptor; 3], &mut MoeRoutedSourceScope<'source, 'group>) -> Result<T>,
    ) -> Result<T> {
        let result = if let Some(mapped)=&mut self.mapped {
            mapped.with_triplet(slot,binding,source,member,consume)
        } else {self.with_triplet_inner(slot, binding, source, member, consume)};
        #[cfg(test)]
        if self.mapped.is_some() && result.is_ok() {
            self.completed_loans=self.completed_loans.checked_add(1).ok_or(Error::Overflow)?;
        }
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
    pub(super) fn is_healthy_cancel(&self, error: &Error, observed: bool) -> bool {
        healthy_cancel(error, observed, self.failed, self.context.is_poisoned())
    }
    pub(super) fn with_triplet_inner<'source, 'group, T>(&mut self, slot: usize, binding: &ModelBinding,
        source: &mut MoeRoutedSourceScope<'source, 'group>, member: usize,
        consume: impl FnOnce([&DeviceBuffer<'ctx>; 3], [MoeWeightDescriptor; 3], &mut MoeRoutedSourceScope<'source, 'group>) -> Result<T>) -> Result<T>
    {
        self.validate_slot(binding, slot)?;
        let fresh = Self::keys(binding, source, member)?;
        let Slot::Completed { keys, .. } = &self.slots[slot] else { return Err(Error::IdentityMismatch); };
        if *keys != fresh { return Err(Error::IdentityMismatch); }
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Completed { keys, buffers } = previous else { return Err(Error::IdentityMismatch); };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let whole = [buffers[0].as_ref().ok_or(Error::IdentityMismatch)?,
                buffers[1].as_ref().ok_or(Error::IdentityMismatch)?,
                buffers[2].as_ref().ok_or(Error::IdentityMismatch)?];
            consume(whole, keys, source)
        }));
        // The caller explicitly finishes at its packet/current-row boundary.
        // The enclosing genuine with_moe_routed_source rejects success without
        // that finish and always attempts cleanup on an error. Do not finish
        // twice or move the callback's source check past its coverage gate.
        self.slots[slot] = Slot::Idle { layer: Some(keys[0].layer), buffers };
        match result {
            Ok(result) => {
                let value = result?;
                if self.context.is_poisoned() { return Err(Error::CudaExecution); }
                #[cfg(test)]
                { self.completed_loans = self.completed_loans.checked_add(1).ok_or(Error::Overflow)?; }
                Ok(value)
            }
            Err(primary) => {
                self.failed = true;
                let _cleanup = self.release_all();
                std::panic::resume_unwind(primary)
            }
        }
    }
    pub(super) fn fail<T>(&mut self, primary: Error) -> Result<T> {
        self.failed = true;
        combine(Err(primary), self.release_all())
    }
    /// Healthy cancellation/iteration drain waits BOTH actual events and discards
    /// incoming expert keys/host payloads, retaining exact whole buffers for reuse.
    /// Caller must drain real CPU work separately before starting another wave.
    pub(in crate::qwen_forward) fn drain(&mut self) -> Result<()> {
        if self.is_failed() { return combine(Err(Error::CudaExecution), self.release_all()); }
        let result = self.drain_inner();
        match result { Ok(()) => Ok(()), Err(primary) => self.fail(primary) }
    }
    pub(super) fn drain_inner(&mut self) -> Result<()> {
        if let Some(mapped)=&mut self.mapped {return mapped.drain();}
        for index in 0..SLOTS {
            let actual = std::mem::replace(&mut self.slots[index], Slot::InUse);
            let (layer, buffers) = match actual {
                Slot::Idle { layer, buffers } => (layer, buffers),
                Slot::Completed { keys, buffers } => (Some(keys[0].layer), buffers),
                Slot::Pending { keys, copy, .. } => {
                    let receipt = copy.wait().map_err(driver_error)?;
                    if receipt.len() != 3 { return Err(Error::IdentityMismatch); }
                    let mut pairs = receipt.into_pairs();
                    let mut buffers = std::array::from_fn(|_| None);
                    let mut valid = true;
                    for (role, buffer) in buffers.iter_mut().enumerate() {
                        if let Some((device, source)) = pairs[role].take() {
                            valid &= device.len() == keys[role].bytes && source.len() == keys[role].bytes;
                            *buffer = Some(device);
                            drop(source);
                        } else { valid = false; }
                    }
                    valid &= !pairs.iter().any(Option::is_some);
                    self.slots[index] = Slot::Idle { layer: Some(keys[0].layer), buffers };
                    if !valid { return Err(Error::IdentityMismatch); }
                    continue;
                }
                Slot::InUse => return Err(Error::IdentityMismatch),
            };
            self.slots[index] = Slot::Idle { layer, buffers };
        }
        Ok(())
    }
    /// Close, errors and Drop attempt every real release, including both pending
    /// event drains. Poison retains unknown native owners and their real charges.
    pub(super) fn release_all(&mut self) -> Result<()> {
        let mut result = self.mapped.as_mut().map_or(Ok(()),MappedStage::release_all);
        for slot in &mut self.slots {
            let actual = std::mem::replace(slot, empty_slot());
            result = combine(result, close_slot(actual));
        }
        if self.context.is_poisoned() { result = combine(result, Err(Error::CudaExecution)); }
        if result.is_err() { self.failed = true; }
        result
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> { self.release_all() }
}
