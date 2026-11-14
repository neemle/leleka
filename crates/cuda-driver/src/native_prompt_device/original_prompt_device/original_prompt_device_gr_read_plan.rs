//! GR read phase of the prompt device: validates the epsilon and weights, builds the plan of spans and weight extents,
//! and runs it under the finite guards, turning a residual into a GR-read lease.

use super::gr_read_phases::{GR_READ_NAMES, GR_READ_ORDER, GrReadPlan};
use super::{
    BufferHandle, DeviceBuffer, Error, GrNativeProfile, GrNormRequest, NativeBatchWorkspace, OriginalDeviceGrRead,
    OriginalDeviceResidual, OriginalPromptDevice, OriginalPromptRows, PhaseGuards, Result, S, WeightExtent,
};

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(in super::super) fn read_gr_impl<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        norm: GrNormRequest,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        let GrNormRequest { epsilon, is_normed: normed } = norm;
        self.profile_tag = if normed { "readn" } else { "read" };
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let t = lease.rows();
        let plan = self.gr_read_plan(lease, workspace, weights)?;
        let v = plan.commands(epsilon, normed)?;
        self.run(
            lease,
            workspace,
            v,
            PhaseGuards { rows: t, stride: 8, order: &GR_READ_ORDER, labels: &GR_READ_NAMES },
        )?;
        Ok(OriginalDeviceGrRead { lease: residual.lease })
    }
    /// The spans and weights of a GR read of the lease's rows.
    fn gr_read_plan(
        &self,
        lease: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
    ) -> Result<GrReadPlan> {
        let h = self.gr_read_spans(lease)?;
        let mut w = [h[0]; 4];
        for (i, n) in [40960, 6553600, 6553600, 81920].into_iter().enumerate() {
            w[i] = self.weight(lease, workspace, weights[i], WeightExtent::new(n, if i == 0 { 4 } else { 2 }))?;
        }
        let low_half = self.profile == GrNativeProfile::HighAndLow;
        Ok(GrReadPlan::new(h, w, self.status()?, lease.rows(), low_half))
    }
    /// The device spans a GR read touches; the low-half ones only when the profile keeps a low half.
    fn gr_read_spans(&self, lease: &OriginalPromptRows<'_, '_, 'ctx>) -> Result<[BufferHandle; 15]> {
        let mut h = [self.status()?; 15];
        for (i, r, n) in [
            (0, S::R, 40960),
            (1, S::GrRS, 16),
            (2, S::XHigh, 20480),
            (4, S::Lo, 1280),
            (5, S::LoHigh, 640),
            (7, S::Gated, 40960),
            (8, S::Mixed, 10240),
            (9, S::MixedHigh, 5120),
            (11, S::MixedHalf, 5120),
            (12, S::Inject, 16),
            (13, S::Block, 10240),
        ] {
            h[i] = Self::span(lease, r, n)?;
        }
        if self.profile == GrNativeProfile::HighAndLow {
            for (i, r, n) in [(3, S::XLow, 20480), (6, S::LoLow, 640), (10, S::MixedLow, 5120)] {
                h[i] = Self::span(lease, r, n)?;
            }
        }
        Ok(h)
    }
}
