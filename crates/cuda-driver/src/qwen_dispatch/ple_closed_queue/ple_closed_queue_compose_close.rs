//! Runs one closed PLE composition: checks inputs, drains the queued kernels, reads results back under the guard.
//! Also owns closing the queue: frees the buffers and unloads the kernel module, or leaks them on a poisoned context.

use super::compose_phases::ComposeHost;
use super::{
    Context, DeviceBuffer, Error, PleClosedCompletion, PleClosedQueue, PleClosedWeights, Result, combine, ffi,
};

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
        let host = self.settle_compose([operation, sync, pop], (commands, reset, host, weights))?;
        self.finish_compose(host)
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
                result = combine(result, release_buffer(self.context, buffer));
            }
        }
        if let Some(module) = self.module.take() {
            result = combine(result, self.unload_module(module));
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

/// A buffer is released, or leaked on a poisoned context; a failed release poisons the context.
fn release_buffer<'ctx>(context: &Context<'ctx>, buffer: DeviceBuffer<'ctx>) -> Result<()> {
    let release = if context.is_poisoned() {
        std::mem::forget(buffer);
        Err(Error::ContextPoisoned)
    } else {
        buffer.release()
    };
    if release.is_err() {
        context.poisoned.set(true);
    }
    release
}
