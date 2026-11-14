//! The public compose entry of the PLE batch queue: stages a batch, uploads, launches the kernels and GEMMs, reads
//! the numerical statuses back and settles the result; the phase helpers it calls live in compose_phases.

use super::{NativeBatchWorkspace, PleBatchCompletion, PleBatchQueue, PleBatchSources, PleClosedWeights, Result};

impl<'ctx> PleBatchQueue<'ctx> {
    /// Literal original batch profile, explicit hi-only or hi+low; no automatic
    /// equivalence to the old F32 MMVF reduction is asserted. Actual binding,
    /// row/position/history provenance must be supplied by the runtime caller.
    pub fn compose<'loan>(
        &'loan mut self,
        workspace: &mut NativeBatchWorkspace<'_>,
        weights: PleClosedWeights<'_, '_>,
        sources: PleBatchSources<'_>,
    ) -> Result<PleBatchCompletion<'loan, 'ctx>> {
        let PleBatchSources { embedding, streams, history } = sources;
        workspace.validate_context(self.context)?;
        let h = self.handles()?;
        let (rows, mut commands, mut host) = self.stage_batch(workspace, &weights, h, (embedding, streams, history))?;
        let context = self.context;
        let guard = context.enter()?;
        let operation = self.upload_batch(&h, &host);
        let blas = workspace.blas()?;
        let (module, pack) = self.batch_modules()?;
        let operation = operation.and_then(|()| self.launch_batch((blas, pack, module), &mut commands));
        let sync = blas.synchronize();
        let operation = self.read_batch_statuses(operation, &sync, h[14], &mut host);
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        let host = self.settle_batch(workspace, [operation, sync, all, pop], (commands, host, weights))?;
        self.finish_batch(rows, host)
    }
}
