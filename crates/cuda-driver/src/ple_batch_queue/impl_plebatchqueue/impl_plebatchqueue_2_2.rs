//! Moved out of the parent module by STRA-338: impl PleBatchQueue (2).

#[allow(unused_imports)]
use super::compose_phases::BatchHost;
use super::*;

impl<'ctx> PleBatchQueue<'ctx> {
    /// Literal original batch profile, explicit hi-only or hi+low; no automatic
    /// equivalence to the old F32 MMVF reduction is asserted. Actual binding,
    /// row/position/history provenance must be supplied by the runtime caller.
    pub fn compose<'loan>(
        &'loan mut self,
        workspace: &mut NativeBatchWorkspace<'_>,
        weights: PleClosedWeights<'_, '_>,
        embedding: &[f32],
        streams: &[f32],
        history: &[f32],
    ) -> Result<PleBatchCompletion<'loan, 'ctx>> {
        workspace.validate_context(self.context)?;
        let h = self.handles()?;
        let rows = self.check_batch_inputs(workspace, h, (embedding, streams, history))?;
        let plan = self.batch_plan(workspace, &weights, h, rows)?;
        let mut commands = self.batch_commands(&plan)?;
        let mut host = BatchHost::new(embedding, streams, history, rows)?;
        let context = self.context;
        let guard = context.enter()?;
        let mut operation = self.upload_batch(&h, &host);
        let blas = workspace.blas()?;
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let pack = self.pack_module.as_ref().ok_or(Error::ContextPoisoned)?;
        if operation.is_ok() {
            operation = self.launch_batch((blas, pack, module), &mut commands);
        }
        let sync = blas.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = context.driver.api.copy_to(h[14], &mut host.statuses);
        }
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            workspace.mark_failed();
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, host, weights));
            context.retain_driver();
            return combine(combine(combine(operation, sync), all), pop)
                .map(|()| unreachable!("uncertain PLE batch drain"));
        }
        combine(combine(combine(operation, sync), all), pop)?;
        if !host.decode_flags() {
            self.failed = true;
            context.poisoned.set(true);
            return Err(Error::InvalidDriverValue("PLE batch finite status"));
        }
        Ok(PleBatchCompletion { owner: self, rows, next: 0, flags: host.flags.into_boxed_slice() })
    }
}
