//! Moved out of the parent module by STRA-338: impl OriginalMtpScalarPrefill (3).

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub(in super::super) fn gr(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        t: usize,
        wh: &[BufferHandle; 11],
        policy: &OriginalMtpScalarPolicy,
    ) -> Result<()> {
        let xn = self.address(7, t * 40960)?;
        let plain = policy.gr == OriginalMtpGrVariant::Plain;
        Self::kernel(
            cmds,
            4,
            if plain { 0 } else { 1 },
            [t as u32, if plain { 1 } else { 4 }, 1],
            [256, 1, 1],
            0,
            vec![self.gr_args(0, t, wh, xn)?],
        )?;
        self.gr_chunks(cmds, GrRows { row_count: t, weights: wh, normalised: xn }, policy)?;
        Self::kernel(cmds, 4, 3, [160, 1, 1], [256, 1, 1], 0, vec![self.gr_args(0, t, wh, xn)?])
    }
    fn gr_chunks(
        &self,
        cmds: &mut Vec<ScalarCommand>,
        rows: GrRows<'_>,
        policy: &OriginalMtpScalarPolicy,
    ) -> Result<()> {
        let GrRows { row_count: t, weights: wh, normalised: xn } = rows;
        let per_token = if policy.gr == OriginalMtpGrVariant::Staged { 2 * 1280 * 4 } else { self.plain_tile * 4 };
        let capacity = (self.shared_limit / per_token).clamp(1, 8);
        for c in (0..t).step_by(capacity) {
            let ct = capacity.min(t - c);
            Self::kernel(
                cmds,
                4,
                self.gr_chunk_kernel(policy),
                [41, 1, 1],
                [256, 1, 1],
                (ct * per_token) as u32,
                vec![self.gr_args(c, ct, wh, xn + (c * 40960) as u64)?],
            )?;
        }
        Ok(())
    }
    fn gr_chunk_kernel(&self, policy: &OriginalMtpScalarPolicy) -> usize {
        if policy.gr == OriginalMtpGrVariant::Staged {
            2
        } else if self.plain_tile == 1280 {
            4
        } else {
            5
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record<'arena, 'loan>(
        &mut self,
        residual: &mut OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        ring: &mut MtpOriginalInt8<'ctx>,
        prior: &MtpInt8Snapshot,
        tokens: &[i32],
        cell0: usize,
        first_needed: usize,
        retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
        policy: &OriginalMtpScalarPolicy,
        cancelled: impl FnMut() -> bool,
    ) -> Result<DraftKvOutcome> {
        let result = self.record_impl(
            residual,
            workspace,
            ring,
            prior,
            tokens,
            cell0,
            first_needed,
            retained,
            policy,
            cancelled,
        );
        self.drain_pending(result, residual, workspace)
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
