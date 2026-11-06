//! Moved out of the parent module by STRA-338: impl PleClosedQueue (2), impl Drop_for_PleClosedQueue, fn staging, fn float_staging.

#[allow(unused_imports)]
use super::compose_phases::ComposeHost;
use super::*;

impl<'ctx> PleClosedQueue<'ctx> {
    /// All actual weights are borrowed through the completed drain. No source,
    /// history, position, phase or session authority can be minted by this API.
    pub fn compose<'loan>(
        &'loan mut self,
        weights: PleClosedWeights<'_, '_>,
        embedding: &[f32],
        streams: &[f32],
        history: &[f32],
    ) -> Result<PleClosedCompletion<'loan, 'ctx>> {
        let handles = self.handles()?;
        self.check_compose_inputs(&weights, (embedding, streams, history))?;
        let mut commands = self.compose_commands(&weights)?;
        let mut host = ComposeHost::new(embedding, streams, history)?;
        let mut reset = ffi::MmqResidentArguments::zero(handles[13], 10);
        let context = self.context;
        let guard = context.enter()?;
        let operation = self.drain_ops(&handles, &mut commands, &mut reset, &mut host);
        let sync = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            context.poisoned.set(true);
        }
        if sync.is_err() || pop.is_err() {
            std::mem::forget((commands, reset, host, weights));
            context.retain_driver();
            return combine(combine(operation, sync), pop).map(|()| unreachable!("uncertain PLE drain"));
        }
        combine(combine(operation, sync), pop)?;
        let Some(flags) = host.decode_flags() else {
            self.failed = true;
            context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("PLE finite status"));
        };
        // Staging is no longer exposed or used once the actual completion drains.
        host.embedding_bytes.clear();
        host.streams_bytes.clear();
        host.history_bytes.clear();
        Ok(PleClosedCompletion {
            owner: self,
            flags,
            streams: host.streams_values.into_boxed_slice(),
            history: host.history_values.into_boxed_slice(),
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        self.finite = None;
        let mut result = Ok(());
        for slot in &mut self.buffers {
            if let Some(buffer) = slot.take() {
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
impl Drop for PleClosedQueue<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
pub(super) fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}
pub(super) fn float_staging(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = staging(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)?;
    for (value, out) in values.iter().zip(bytes.as_chunks_mut::<4>().0) {
        out.copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
