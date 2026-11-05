//! Moved out of the parent module by STRA-338: fn words, fn staging, impl GdnFusedT1, impl Drop_for_GdnFusedT1, impl GdnFusedT1, impl GdnFusedPrefix.

#[allow(unused_imports)]
use super::*;

pub(super) fn words<T>(bytes: &[u8], decode: fn([u8; 4]) -> T) -> Result<Box<[T]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| decode(*word)));
    Ok(values.into_boxed_slice())
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl GdnFusedT1<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        if let Some(module) = self.module.take() {
            let release = if self.context.is_poisoned() {
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(guard) => {
                        let unload = self.context.driver.api.unload(module);
                        let pop = guard.finish();
                        combine(unload, pop)
                    }
                    Err(error) => Err(error),
                }
            };
            if release.is_err() {
                self.context.poisoned.set(true);
                self.context.retain_driver();
            }
            result = combine(result, release);
        }
        result
    }
}
impl Drop for GdnFusedT1<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

// Only completed real journal operands may be passed by the runtime. This method
// produces state/readout numerics; it does not mint session or row authority.
impl GdnFusedT1<'_> {
    #[allow(clippy::too_many_arguments)]
    pub fn replay_state_from_products(
        &mut self,
        state: &DeviceBuffer<'_>,
        qk: &DeviceBuffer<'_>,
        h: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        beta: &DeviceBuffer<'_>,
        next: &DeviceBuffer<'_>,
        readout: &DeviceBuffer<'_>,
    ) -> Result<bool> {
        let mut prefix = self.begin()?;
        let input = prefix.bind(Role::Resident, state, STATE_WORDS * F32)?;
        let qk_h = prefix.bind(Role::Qkv, qk, C * F32)?;
        let h_h = prefix.bind(Role::H, h, C * F32)?;
        let gate_h = prefix.bind(Role::Gate, gate, HV * F32)?;
        let beta_h = prefix.bind(Role::Beta, beta, HV * F32)?;
        let output = prefix.bind(Role::NextState, next, STATE_WORDS * F32)?;
        let y = prefix.bind(Role::Y, readout, VALUES * F32)?;
        prefix.push(
            FusedKernel::ReplayState,
            ([HV as u32, 1, 1], [S as u32, 4, 1]),
            &[
                ffi::KernelArg::Pointer(input),
                ffi::KernelArg::Pointer(qk_h),
                ffi::KernelArg::Pointer(h_h),
                ffi::KernelArg::Pointer(gate_h),
                ffi::KernelArg::Pointer(beta_h),
                ffi::KernelArg::Pointer(output),
                ffi::KernelArg::Pointer(y),
            ],
        )?;
        // Earlier words remain the actual zero-reset unused slots; only this
        // fixed operation's two full output scans contribute numeric witnesses.
        prefix.checks = GdnFusedStage::Y.slot();
        prefix.scan(GdnFusedStage::Y, Role::Y)?;
        prefix.scan(GdnFusedStage::State, Role::NextState)?;
        let drained = prefix.drain(false)?;
        Ok(drained.refusal.is_none())
    }
}
impl GdnFusedPrefix<'_, '_> {
    /// Completed native row; state stays in its actual exclusive journal owner.
    /// No full host state allocation/readback and no new session certificate.
    pub fn finish_device(self) -> Result<Option<GdnFusedStage>> {
        let complete = self.step == Step::Fetch && self.refusal.is_none();
        let mut prefix = self;
        if !complete && prefix.refusal.is_none() {
            prefix.refusal = Some(Error::InvalidQwenShape);
        }
        let drained = prefix.drain(false)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(drained.refusal)
    }
}
