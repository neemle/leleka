//! Applies PLE (per-layer embedding) to the prompt residual in sub-batches: builds each chunk's commands, runs them,
//! and marks the history failed if a chunk errors. The command lists themselves live in ple_apply_phases.

use super::ple_apply_phases::ple_commands;
use super::{
    NativeBatchWorkspace, OriginalDeviceResidual, OriginalPleHistory, OriginalPromptDevice, PleClosedWeights, Result,
};

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub fn apply_ple<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: PleClosedWeights<'_, '_>,
        history: &mut OriginalPleHistory<'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "ple";
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        let hist = self.ple_history_handle(history, workspace)?;
        let pw = self.ple_weights(lease, workspace, &weights)?;
        let sb = lease.ple_subbatch_capacity()?;
        let total = lease.rows();
        for first in (0..total).step_by(sb) {
            let t = sb.min(total - first);
            let chunk = self.ple_chunk(lease, workspace, (hist, &pw), (first, t, total))?;
            let v = ple_commands(&chunk, &pw, hist, t)?;
            if let Err(e) = self.run_ple_chunk(lease, workspace, v, t) {
                history.failed = true;
                return Err(e);
            }
        }
        Ok(residual)
    }
}
