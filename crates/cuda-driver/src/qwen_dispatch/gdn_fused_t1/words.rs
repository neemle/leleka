//! Methods of `GdnFusedT1`: `close_inner`, `release_status`, `release_module`, `replay_state_from_products`.
//! Methods of `GdnFusedPrefix`: `bind_replay`, `finish_device`. Implements `Drop for GdnFusedT1`.

use super::{
    C, DeviceBuffer, Error, F32, FusedKernel, GdnFusedPrefix, GdnFusedStage, GdnFusedT1, GdnReplayBuffers, HV, Result,
    Role, S, STATE_WORDS, Step, VALUES, combine, ffi,
};

pub(super) fn words<T>(bytes: &[u8], decode: fn([u8; 4]) -> T) -> Result<Box<[T]>> {
    let mut values = Vec::new();
    values.try_reserve_exact(bytes.len() / 4).map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| decode(*word)));
    Ok(values.into_boxed_slice())
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl GdnFusedT1<'_> {
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            result = combine(result, self.release_status(buffer));
        }
        if let Some(module) = self.module.take() {
            result = combine(result, self.release_module(module));
        }
        result
    }
    fn release_status(&self, buffer: DeviceBuffer<'_>) -> Result<()> {
        let release = if self.context.is_poisoned() {
            std::mem::forget(buffer);
            Err(Error::ContextPoisoned)
        } else {
            buffer.release()
        };
        if release.is_err() {
            self.context.poisoned.set(true);
        }
        release
    }
    fn release_module(&self, module: ffi::ModuleHandle) -> Result<()> {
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
        release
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
    pub fn replay_state_from_products(&mut self, buffers: GdnReplayBuffers<'_>) -> Result<bool> {
        let GdnReplayBuffers { state, qk, h, gate, beta, next, readout } = buffers;
        let mut prefix = self.begin()?;
        let arguments = prefix.bind_replay([state, qk, h, gate, beta, next, readout])?;
        prefix.push(FusedKernel::ReplayState, ([HV as u32, 1, 1], [S as u32, 4, 1]), &arguments)?;
        // Earlier words remain the actual zero-reset unused slots; only this
        // fixed operation's two full output scans contribute numeric witnesses.
        prefix.checks = GdnFusedStage::Y.slot();
        prefix.scan(GdnFusedStage::Y, Role::Y)?;
        prefix.scan(GdnFusedStage::State, Role::NextState)?;
        let drained = prefix.drain(false)?;
        Ok(drained.refusal.is_none())
    }
}

impl<'lease, 'ctx> GdnFusedPrefix<'lease, 'ctx> {
    /// Binds the seven journal operands of the replay (state, Q/K, H, gate, beta, next state, readout) in order.
    fn bind_replay(
        &mut self,
        [state, qk, h, gate, beta, next, readout]: [&'lease DeviceBuffer<'lease>; 7],
    ) -> Result<[ffi::KernelArg; 7]> {
        let input = self.bind(Role::Resident, state, STATE_WORDS * F32)?;
        let qk_h = self.bind(Role::Qkv, qk, C * F32)?;
        let h_h = self.bind(Role::H, h, C * F32)?;
        let gate_h = self.bind(Role::Gate, gate, HV * F32)?;
        let beta_h = self.bind(Role::Beta, beta, HV * F32)?;
        let output = self.bind(Role::NextState, next, STATE_WORDS * F32)?;
        let y = self.bind(Role::Y, readout, VALUES * F32)?;
        Ok([input, qk_h, h_h, gate_h, beta_h, output, y].map(ffi::KernelArg::Pointer))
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
