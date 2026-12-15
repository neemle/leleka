//! Replay of the accepted prefix on the verification workspace: after a verify round, re-run only the accepted rows
//! from the untouched device prior and return the resulting `GdnPrior`. Checks cancellation between rows.
//! Also cleanup and Drop of the workspace and of pooled rows.
use crate::qwen_forward::gdn::shape_of;

use super::{
    ActiveLease, DeviceBuffer, Error, GdnPrior, GdnShape, GdnStateFiniteGuard, PoolRow, Rc, ReplaySeal, Result, Stage,
    VerifiedRow, VerifiedRowBuffers, Weak, Workspace, chain, compute_row, counts, download, driver_error,
};

impl<'ctx> Workspace<'ctx> {
    pub(in crate::qwen_forward) fn replay(
        &mut self,
        lease: &Rc<ActiveLease>,
        rows: &[Rc<VerifiedRow>],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<GdnPrior> {
        self.check(lease)?;
        let last = rows.last().ok_or(Error::IdentityMismatch)?;
        if rows.len() > lease.count {
            return Err(Error::IdentityMismatch);
        }
        let start = &last.start;
        let prior = start.prior();
        let mut state = 0usize;
        for (index, row) in rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            state = self.replay_row(lease, prior, (index, row), state)?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        self.replayed_prior(lease, prior, (last, rows.len()), state)
    }
    fn replayed_prior(
        &self,
        lease: &Rc<ActiveLease>,
        prior: &GdnPrior,
        (last, count): (&Rc<VerifiedRow>, usize),
        state: usize,
    ) -> Result<GdnPrior> {
        let state_buffer = self.states[state].as_ref().ok_or(Error::IdentityMismatch)?;
        let values = download(state_buffer, shape_of(self.context).state)?;
        let mut history = Vec::new();
        history.try_reserve_exact(shape_of(self.context).history).map_err(|_| Error::InputAllocation)?;
        history.extend_from_slice(&last.history);
        GdnPrior::from_verified_prefix(
            prior,
            ReplaySeal { lease: lease.clone(), last: last.clone(), count },
            values,
            history.into_boxed_slice(),
        )
    }
    // Replay one accepted row; returns the state owner that now holds its result.
    fn replay_row(
        &mut self,
        lease: &Rc<ActiveLease>,
        prior: &GdnPrior,
        (index, row): (usize, &Rc<VerifiedRow>),
        state: usize,
    ) -> Result<usize> {
        row.validate(lease, prior.layer(), index, row.row.identity())?;
        let slot = Self::slot(shape_of(self.context), prior.layer(), index)?;
        self.check_saved_row(slot, row)?;
        let input = if index == 0 { 2 } else { state };
        let output = if index == 0 { 0 } else { 1 - state };
        // Re-upload untouched actual prior once per replayed layer. The same
        // third whole owner is immutable throughout its accepted prefix.
        if index == 0 {
            self.reupload_prior(lease, prior)?;
        }
        let mut out = self.states[output].take().ok_or(Error::IdentityMismatch)?;
        let operation = self.replay_step(lease, slot, input, &mut out);
        self.states[output] = Some(out);
        self.settle_replay(lease, operation)?;
        Ok(output)
    }
    // A refused replay step refuses the lease and latches a CUDA failure.
    fn settle_replay(&self, lease: &Rc<ActiveLease>, operation: Result<()>) -> Result<()> {
        if let Err(primary) = operation {
            lease.refuse();
            if primary == Error::CudaExecution {
                self.failed.set(true);
            }
            return Err(primary);
        }
        Ok(())
    }
    fn check_saved_row(&self, slot: usize, row: &Rc<VerifiedRow>) -> Result<()> {
        if self.ready[slot].as_ref().and_then(Weak::upgrade).is_none_or(|saved| !Rc::ptr_eq(&saved, row)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn replay_step(
        &mut self,
        lease: &Rc<ActiveLease>,
        slot: usize,
        input: usize,
        out: &mut DeviceBuffer<'ctx>,
    ) -> Result<()> {
        // Preserve the completed full readout finite boundary even on replay.
        if !self.replay_native(lease, slot, input, out)? {
            self.replay_composed(slot, input, out)?;
        }
        Ok(())
    }
    fn replay_composed(&mut self, slot: usize, input: usize, out: &mut DeviceBuffer<'ctx>) -> Result<()> {
        let operands = &self.operands[slot];
        let buffers = VerifiedRowBuffers {
            state: self.states[input].as_ref().ok_or(Error::IdentityMismatch)?,
            products: [
                operands[0].as_ref().ok_or(Error::IdentityMismatch)?,
                operands[1].as_ref().ok_or(Error::IdentityMismatch)?,
                operands[2].as_ref().ok_or(Error::IdentityMismatch)?,
                operands[3].as_ref().ok_or(Error::IdentityMismatch)?,
            ],
            next: out,
            readout: self.readout.as_mut().ok_or(Error::IdentityMismatch)?,
        };
        let _ = compute_row(self.context, buffers, self.guard.as_mut().ok_or(Error::IdentityMismatch)?)?;
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn replay_native(
        &mut self,
        lease: &Rc<ActiveLease>,
        slot: usize,
        input: usize,
        out: &DeviceBuffer<'ctx>,
    ) -> Result<bool> {
        let Some((generation, program)) = &self.native_fused else {
            return Ok(false);
        };
        if *generation != lease.generation {
            return Err(Error::IdentityMismatch);
        }
        let mut program = program.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        program.validate_context(self.context).map_err(driver_error)?;
        let operands = &self.operands[slot];
        if !Self::native_replay_state(&mut program, &self.states[input], operands, (out, &self.readout))? {
            return Err(Error::NonFinite);
        }
        // Preserve the actual complete state boundary and whole
        // readout domain on accepted-prefix replay.
        Self::native_boundary(&mut self.guard, out, &self.readout, shape_of(self.context).values)?;
        Ok(true)
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    fn replay_native(&mut self, _: &Rc<ActiveLease>, _: usize, _: usize, _: &DeviceBuffer<'ctx>) -> Result<bool> {
        Ok(false)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn native_replay_state(
        program: &mut leleka_cuda_driver::GdnFusedT1<'ctx>,
        state: &Option<DeviceBuffer<'ctx>>,
        operands: &[Option<DeviceBuffer<'ctx>>; 4],
        (out, readout): (&DeviceBuffer<'ctx>, &Option<DeviceBuffer<'ctx>>),
    ) -> Result<bool> {
        program
            .replay_state_from_products(leleka_cuda_driver::GdnReplayBuffers {
                state: state.as_ref().ok_or(Error::IdentityMismatch)?,
                qk: operands[0].as_ref().ok_or(Error::IdentityMismatch)?,
                h: operands[1].as_ref().ok_or(Error::IdentityMismatch)?,
                gate: operands[2].as_ref().ok_or(Error::IdentityMismatch)?,
                beta: operands[3].as_ref().ok_or(Error::IdentityMismatch)?,
                next: out,
                readout: readout.as_ref().ok_or(Error::IdentityMismatch)?,
            })
            .map_err(driver_error)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn native_boundary(
        guard: &mut Option<GdnStateFiniteGuard<'ctx>>,
        out: &DeviceBuffer<'ctx>,
        readout: &Option<DeviceBuffer<'ctx>>,
        values: usize,
    ) -> Result<()> {
        if !guard.as_mut().ok_or(Error::IdentityMismatch)?.check_next_state(out).map_err(driver_error)? {
            return Err(Error::NonFinite);
        }
        let _ = download(readout.as_ref().ok_or(Error::IdentityMismatch)?, values)?;
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.cleanup()
    }
    pub(in super::super) fn cleanup(&mut self) -> Result<()> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.native_fused = None;
        }
        let mut failure = None;
        if let Some(guard) = self.guard.take()
            && let Err(error) = guard.close()
        {
            self.failed.set(true);
            failure.get_or_insert(driver_error(error));
        }
        for row in &mut self.operands {
            for buffer in row {
                if let Some(buffer) = buffer.take()
                    && let Err(error) = buffer.release()
                {
                    self.failed.set(true);
                    failure.get_or_insert(driver_error(error));
                }
            }
        }
        for buffer in self.states.iter_mut().filter_map(Option::take).chain(self.readout.take()) {
            if let Err(error) = buffer.release() {
                self.failed.set(true);
                failure.get_or_insert(driver_error(error));
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for Workspace<'_> {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}
impl ReplaySeal {
    pub(in super::super::super) fn validate_prior(&self, prior: &GdnPrior) -> Result<u64> {
        if !self.last.start.prior().same_state(prior)
            || self.count == 0
            || self.count > self.lease.count
            || self.last.row.ordinal() + 1 != self.count
        {
            return Err(Error::IdentityMismatch);
        }
        self.last.validate(&self.lease, prior.layer(), self.count - 1, self.last.row.identity())?;
        prior.next_position().checked_add(self.count as u64).ok_or(Error::Overflow)
    }
}
impl<'ctx> PoolRow<'ctx> {
    pub(in super::super::super) fn take(&mut self, role: chain::Role) -> Result<Option<DeviceBuffer<'ctx>>> {
        let index = match role {
            chain::Role::Qk => 0,
            chain::Role::H => 1,
            chain::Role::Gate => 2,
            chain::Role::Beta => 3,
            _ => return Ok(None),
        };
        self.owner.try_borrow().map_err(|_| Error::IdentityMismatch)?.check(&self.lease)?;
        Ok(Some(self.buffers[index].take().ok_or(Error::IdentityMismatch)?))
    }
    pub(in super::super::super) fn put(&mut self, role: chain::Role, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        if role == chain::Role::Readout {
            return self.owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.put_readout(buffer);
        }
        let index = match role {
            chain::Role::Qk => 0,
            chain::Role::H => 1,
            chain::Role::Gate => 2,
            chain::Role::Beta => 3,
            _ => return Err(Error::IdentityMismatch),
        };
        let mut owner = self.owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        if owner.operands[self.index][index].is_some() || buffer.len() != counts(shape_of(owner.context))[index] * 4 {
            owner.failed.set(true);
            return Err(Error::IdentityMismatch);
        }
        owner.operands[self.index][index] = Some(buffer);
        Ok(())
    }
}
impl Drop for PoolRow<'_> {
    fn drop(&mut self) {
        for index in 0..4 {
            if let Some(buffer) = self.buffers[index].take() {
                let role = [chain::Role::Qk, chain::Role::H, chain::Role::Gate, chain::Role::Beta][index];
                let _ = self.put(role, buffer);
            }
        }
    }
}
