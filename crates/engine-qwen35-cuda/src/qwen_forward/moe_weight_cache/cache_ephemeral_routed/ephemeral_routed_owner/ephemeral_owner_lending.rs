//! Loan, drain and release of the ephemeral routed owner: a completed triplet is lent once to a synchronous callback
//! and returns to idle. Drain waits for every pending copy and keeps the buffers; release closes everything and
//! poisons the owner on any failure so a half-released slot is never reused.

use super::{
    Buffers, DeviceBuffer, EphemeralRoutedOwner, Error, MappedStage, MoeRoutedSourceScope, MoeWeightDescriptor,
    PendingOwnedCopy, Result, SLOTS, Slot, TripletLoanRequest, close_slot, combine, driver_error, empty_slot,
};

impl<'ctx> EphemeralRoutedOwner<'ctx> {
    fn loan_completed(
        &mut self,
        slot: usize,
        fresh: &[MoeWeightDescriptor; 3],
    ) -> Result<([MoeWeightDescriptor; 3], Buffers<'ctx>)> {
        let Slot::Completed { keys, .. } = &self.slots[slot] else {
            return Err(Error::IdentityMismatch);
        };
        if keys != fresh {
            return Err(Error::IdentityMismatch);
        }
        let previous = std::mem::replace(&mut self.slots[slot], Slot::InUse);
        let Slot::Completed { keys, buffers } = previous else {
            return Err(Error::IdentityMismatch);
        };
        Ok((keys, buffers))
    }
    pub(in super::super) fn borrow_triplet<'b>(buffers: &'b Buffers<'ctx>) -> Result<[&'b DeviceBuffer<'ctx>; 3]> {
        Ok([
            buffers[0].as_ref().ok_or(Error::IdentityMismatch)?,
            buffers[1].as_ref().ok_or(Error::IdentityMismatch)?,
            buffers[2].as_ref().ok_or(Error::IdentityMismatch)?,
        ])
    }
    pub(in super::super) fn with_triplet_inner<'source, 'group, T>(
        &mut self,
        request: TripletLoanRequest<'_>,
        source: &mut MoeRoutedSourceScope<'source, 'group>,
        consume: impl FnOnce(
            [&DeviceBuffer<'ctx>; 3],
            [MoeWeightDescriptor; 3],
            &mut MoeRoutedSourceScope<'source, 'group>,
        ) -> Result<T>,
    ) -> Result<T> {
        let TripletLoanRequest { binding, member, slot } = request;
        self.validate_slot(binding, slot)?;
        let fresh = Self::keys(binding, source, member)?;
        let (keys, buffers) = self.loan_completed(slot, &fresh)?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            consume(Self::borrow_triplet(&buffers)?, keys, source)
        }));
        // The caller explicitly finishes at its packet/current-row boundary.
        // The enclosing genuine with_moe_routed_source rejects success without
        // that finish and always attempts cleanup on an error. Do not finish
        // twice or move the callback's source check past its coverage gate.
        self.slots[slot] = Slot::Idle { layer: Some(keys[0].layer), buffers };
        self.settle_inner_loan(result)
    }
    fn settle_inner_loan<T>(&mut self, result: std::thread::Result<Result<T>>) -> Result<T> {
        match result {
            Ok(result) => {
                let value = result?;
                if self.context.is_poisoned() {
                    return Err(Error::CudaExecution);
                }
                #[cfg(test)]
                {
                    self.completed_loans = self.completed_loans.checked_add(1).ok_or(Error::Overflow)?;
                }
                Ok(value)
            }
            Err(primary) => {
                self.failed = true;
                let _cleanup = self.release_all();
                std::panic::resume_unwind(primary)
            }
        }
    }
    pub(in super::super) fn fail<T>(&mut self, primary: Error) -> Result<T> {
        self.failed = true;
        combine(Err(primary), self.release_all())
    }
    /// Healthy cancellation/iteration drain waits BOTH actual events and discards
    /// incoming expert keys/host payloads, retaining exact whole buffers for reuse.
    /// Caller must drain real CPU work separately before starting another wave.
    pub(in crate::qwen_forward) fn drain(&mut self) -> Result<()> {
        if self.is_failed() {
            return combine(Err(Error::CudaExecution), self.release_all());
        }
        let result = self.drain_inner();
        match result {
            Ok(()) => Ok(()),
            Err(primary) => self.fail(primary),
        }
    }
    fn drain_pending(
        &mut self,
        index: usize,
        keys: [MoeWeightDescriptor; 3],
        copy: PendingOwnedCopy<'ctx>,
    ) -> Result<()> {
        let receipt = copy.wait().map_err(driver_error)?;
        if receipt.len() != 3 {
            return Err(Error::IdentityMismatch);
        }
        let (buffers, valid) = Self::unpack_pairs(receipt.into_pairs(), &keys);
        self.slots[index] = Slot::Idle { layer: Some(keys[0].layer), buffers };
        if !valid {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn drain_inner(&mut self) -> Result<()> {
        if let Some(mapped) = &mut self.mapped {
            return mapped.drain();
        }
        for index in 0..SLOTS {
            let actual = std::mem::replace(&mut self.slots[index], Slot::InUse);
            let (layer, buffers) = match actual {
                Slot::Idle { layer, buffers } => (layer, buffers),
                Slot::Completed { keys, buffers } => (Some(keys[0].layer), buffers),
                Slot::Pending { keys, copy, .. } => {
                    self.drain_pending(index, keys, copy)?;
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
    pub(in super::super) fn release_all(&mut self) -> Result<()> {
        let mut result = self.mapped.as_mut().map_or(Ok(()), MappedStage::release_all);
        for slot in &mut self.slots {
            let actual = std::mem::replace(slot, empty_slot());
            result = combine(result, close_slot(actual));
        }
        if self.context.is_poisoned() {
            result = combine(result, Err(Error::CudaExecution));
        }
        if result.is_err() {
            self.failed = true;
        }
        result
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.release_all()
    }
}
