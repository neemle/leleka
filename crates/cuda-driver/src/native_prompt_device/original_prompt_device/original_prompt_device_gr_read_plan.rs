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
        super::super::traced("gr read validate", self.validate(lease, workspace))?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let t = lease.rows();
        let plan = super::super::traced("gr read plan", self.gr_read_plan(lease, workspace, weights))?;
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
        let h = super::super::traced("gr read spans", self.gr_read_spans(lease))?;
        let shape = super::super::traced("hc shape", self.shape())?;
        let mut w = [h[0]; 4];
        let extents = [shape.norm_bytes(), shape.down_bytes(), shape.up_bytes(), shape.inject_bytes()];
        for (i, n) in extents.into_iter().enumerate() {
            let extent = WeightExtent::new(n, if i == 0 { 4 } else { 2 });
            w[i] = super::super::traced("gr read weight", self.weight(lease, workspace, weights[i], extent))?;
        }
        let low_half = self.profile == GrNativeProfile::HighAndLow;
        Ok(GrReadPlan::new(h, w, self.status()?, (lease.rows(), low_half), self.dims()))
    }
    /// The device spans a GR read touches; the low-half ones only when the profile keeps a low half.
    fn gr_read_spans(&self, lease: &OriginalPromptRows<'_, '_, 'ctx>) -> Result<[BufferHandle; 15]> {
        let m = self.dims();
        let (d, n, lr, hc) = (m.hc_width(), m.n, m.hc_lr, m.hc);
        let mut h = [self.status()?; 15];
        for (i, r, bytes) in [
            (0, S::R, d * 4),
            (1, S::GrRS, hc * 4),
            (2, S::XHigh, d * 2),
            (4, S::Lo, lr * 4),
            (5, S::LoHigh, lr * 2),
            (7, S::Gated, d * 4),
            (8, S::Mixed, n * 4),
            (9, S::MixedHigh, n * 2),
            (11, S::MixedHalf, n * 2),
            (12, S::Inject, hc * 4),
            (13, S::Block, n * 4),
        ] {
            h[i] = Self::span(lease, r, bytes)?;
        }
        if self.profile == GrNativeProfile::HighAndLow {
            for (i, r, bytes) in [(3, S::XLow, d * 2), (6, S::LoLow, lr * 2), (10, S::MixedLow, n * 2)] {
                h[i] = Self::span(lease, r, bytes)?;
            }
        }
        Ok(h)
    }
}
