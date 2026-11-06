//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice (5).

#[allow(unused_imports)]
use super::gr_read_phases::GrReadPlan;
use super::*;

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub(in super::super) fn read_gr_impl<'arena, 'loan>(
        &mut self,
        mut residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
        normed: bool,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        self.profile_tag = if normed { "readn" } else { "read" };
        let lease = &mut residual.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let t = lease.rows();
        let h = self.gr_read_spans(lease)?;
        let mut w = [h[0]; 4];
        for (i, n) in [40960, 6553600, 6553600, 81920].into_iter().enumerate() {
            w[i] = self.weight(lease, workspace, weights[i], n, if i == 0 { 4 } else { 2 })?;
        }
        let low_half = self.profile == GrNativeProfile::HighAndLow;
        let plan = GrReadPlan::new(h, w, self.status()?, t, low_half);
        let mut v = Vec::new();
        v.try_reserve_exact(20).map_err(|_| Error::HostAllocation)?;
        let fused = fused_scans();
        plan.push_norm(&mut v, epsilon, normed, fused);
        plan.push_projections(&mut v, fused);
        plan.push_mix(&mut v, fused);
        self.run(
            lease,
            workspace,
            v,
            t,
            8,
            &[0, 1, 2, 3, 6, 4, 5],
            &[
                "GR native norm",
                "GR native down",
                "GR native silu",
                "GR native up",
                "GR native products",
                "GR native mixed",
                "GR native inject",
                "GR native candidate",
            ],
        )?;
        Ok(OriginalDeviceGrRead { lease: residual.lease })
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
