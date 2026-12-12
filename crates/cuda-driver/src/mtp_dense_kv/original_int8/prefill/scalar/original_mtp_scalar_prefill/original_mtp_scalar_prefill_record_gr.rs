//! Records the GR kernels of the scalar prefill (norm, chunked projection, reduction) per prompt rows, and the public
//! record entry that adds the draft K/V of the rows and drains any pending graphs.

use super::{
    BufferHandle, DraftKvOutcome, GrRows, LaunchShape, NativeBatchWorkspace, OriginalDeviceResidual,
    OriginalMtpGrVariant, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, PrefillRows, RecordRun, Result,
    ScalarCommand, ScalarDraftKvSources, combine,
};

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub(in super::super) fn gr(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        t: usize,
        wh: &[BufferHandle; 11],
        policy: &OriginalMtpScalarPolicy,
    ) -> Result<()> {
        let xn = self.address(7, t * 4 * self.shape.hc_width())?;
        let plain = policy.gr == OriginalMtpGrVariant::Plain;
        Self::kernel(
            cmds,
            4,
            if plain { 0 } else { 1 },
            LaunchShape::new([t as u32, if plain { 1 } else { self.shape.hc as u32 }, 1], [256, 1, 1], 0),
            vec![self.gr_args(0, t, wh, xn)?],
        )?;
        self.gr_chunks(cmds, GrRows { row_count: t, weights: wh, normalised: xn }, policy)?;
        // One block per 16 columns of a stream.
        let up_blocks = (self.shape.n / 16) as u32;
        Self::kernel(cmds, 4, 3, LaunchShape::new([up_blocks, 1, 1], [256, 1, 1], 0), vec![self.gr_args(0, t, wh, xn)?])
    }
    fn gr_chunks(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        rows: GrRows<'_>,
        policy: &OriginalMtpScalarPolicy,
    ) -> Result<()> {
        let GrRows { row_count: t, weights: wh, normalised: xn } = rows;
        let n = self.shape.n;
        let per_token = if policy.gr == OriginalMtpGrVariant::Staged { 2 * (n / 2) * 4 } else { self.plain_tile * 4 };
        let capacity = (self.shared_limit / per_token).clamp(1, 8);
        // One block per eight rows of the down matrix, and one more for the inject rows.
        let blocks = (self.shape.hc_lr / 8 + 1) as u32;
        for c in (0..t).step_by(capacity) {
            let ct = capacity.min(t - c);
            Self::kernel(
                cmds,
                4,
                self.gr_chunk_kernel(policy),
                LaunchShape::new([blocks, 1, 1], [256, 1, 1], (ct * per_token) as u32),
                vec![self.gr_args(c, ct, wh, xn + (c * 4 * self.shape.hc_width()) as u64)?],
            )?;
        }
        Ok(())
    }
    fn gr_chunk_kernel(&self, policy: &OriginalMtpScalarPolicy) -> usize {
        if policy.gr == OriginalMtpGrVariant::Staged {
            2
        } else if self.plain_tile == self.shape.n / 2 {
            4
        } else {
            5
        }
    }
    /// Records the scalar draft K/V of the prompt `rows` and drains the stream when anything is still pending.
    pub fn record<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        run: &mut RecordRun<'_, 'ctx, impl FnMut() -> bool>,
        rows: PrefillRows<'_>,
        sources: ScalarDraftKvSources<'_, 'ctx>,
    ) -> Result<DraftKvOutcome> {
        let result = self.record_impl(residual, run, rows, sources);
        self.drain_pending(result, residual, run.workspace)
    }
    fn drain_pending<T>(
        &mut self,
        result: Result<T>,
        residual: &mut OriginalDeviceResidual<'_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<T> {
        if self.has_pending {
            let drained = self.drain_graphs(residual.lease_mut(), workspace);
            return combine(result, drained);
        }
        result
    }
}
