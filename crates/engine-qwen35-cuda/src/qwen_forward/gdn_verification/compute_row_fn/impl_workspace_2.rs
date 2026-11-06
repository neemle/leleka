//! Moved out of the parent module by STRA-338: impl Workspace (2), impl Drop_for_Workspace, impl ReplaySeal, impl PoolRow, impl Drop_for_PoolRow.

#[allow(unused_imports)]
use super::*;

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
            row.validate(lease, prior.layer(), index, row.row.identity())?;
            let slot = Self::slot(prior.layer(), index)?;
            if self.ready[slot].as_ref().and_then(Weak::upgrade).is_none_or(|saved| !Rc::ptr_eq(&saved, row)) {
                return Err(Error::IdentityMismatch);
            }
            let input = if index == 0 { 2 } else { state };
            let output = if index == 0 { 0 } else { 1 - state };
            // Re-upload untouched actual prior once per replayed layer. The same
            // third whole owner is immutable throughout its accepted prefix.
            if index == 0 {
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(STATE_ELEMENTS * 4).map_err(|_| Error::InputAllocation)?;
                for value in prior.values() {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                self.states[2].as_mut().ok_or(Error::IdentityMismatch)?.copy_from_owned(bytes).map_err(|error| {
                    self.failed.set(true);
                    lease.refuse();
                    driver_error(error)
                })?;
            }
            let operands = &self.operands[slot];
            let mut out = self.states[output].take().ok_or(Error::IdentityMismatch)?;
            let operation = (|| -> Result<()> {
                // Preserve the completed full readout finite boundary even on replay.
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let native_completed = if let Some((generation, program)) = &self.native_fused {
                    if *generation != lease.generation {
                        return Err(Error::IdentityMismatch);
                    }
                    let mut program = program.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
                    program.validate_context(self.context).map_err(driver_error)?;
                    if !program
                        .replay_state_from_products(
                            self.states[input].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[0].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[1].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[2].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[3].as_ref().ok_or(Error::IdentityMismatch)?,
                            &out,
                            self.readout.as_ref().ok_or(Error::IdentityMismatch)?,
                        )
                        .map_err(driver_error)?
                    {
                        return Err(Error::NonFinite);
                    }
                    // Preserve the actual complete state boundary and whole
                    // readout domain on accepted-prefix replay.
                    if !self
                        .guard
                        .as_mut()
                        .ok_or(Error::IdentityMismatch)?
                        .check_next_state(&out)
                        .map_err(driver_error)?
                    {
                        return Err(Error::NonFinite);
                    }
                    let _ = download(self.readout.as_ref().ok_or(Error::IdentityMismatch)?, VALUES)?;
                    true
                } else {
                    false
                };
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                let native_completed = false;
                if !native_completed {
                    let _ = compute_row(
                        self.context,
                        self.states[input].as_ref().ok_or(Error::IdentityMismatch)?,
                        [
                            operands[0].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[1].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[2].as_ref().ok_or(Error::IdentityMismatch)?,
                            operands[3].as_ref().ok_or(Error::IdentityMismatch)?,
                        ],
                        &mut out,
                        self.readout.as_mut().ok_or(Error::IdentityMismatch)?,
                        self.guard.as_mut().ok_or(Error::IdentityMismatch)?,
                    )?;
                }
                Ok(())
            })();
            self.states[output] = Some(out);
            if let Err(primary) = operation {
                lease.refuse();
                if primary == Error::CudaExecution {
                    self.failed.set(true);
                }
                return Err(primary);
            }
            state = output;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let values = download(self.states[state].as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
        let mut history = Vec::new();
        history.try_reserve_exact(HISTORY_ELEMENTS).map_err(|_| Error::InputAllocation)?;
        history.extend_from_slice(&last.history);
        GdnPrior::from_verified_prefix(
            prior,
            ReplaySeal { lease: lease.clone(), last: last.clone(), count: rows.len() },
            values,
            history.into_boxed_slice(),
        )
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
        if owner.operands[self.index][index].is_some() || buffer.len() != COUNTS[index] * 4 {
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
