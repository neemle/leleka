//! GR injection phase: rechecks the finished block, then writes the GR output back into the residual rows, plain or
//! fused with the following RMS norm (inject_gr_fused), under the finite guards; also the explicit close.

use super::inject_phases::{inject_commands, inject_fused_commands};
use super::{
    BufferHandle, DeviceBuffer, Error, NativeBatchWorkspace, OriginalDeviceBlock, OriginalDeviceNormedResidual,
    OriginalDeviceResidual, OriginalPromptDevice, OriginalPromptRows, Result, WeightExtent,
};

impl<'ctx> OriginalPromptDevice<'ctx> {
    /// A completed real attention/MoE producer moved the read lease into Block.
    /// Recheck its full actual Block before the Original ascending R write.
    pub fn inject_gr<'arena, 'loan>(
        &mut self,
        mut block: OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.profile_tag = "injectchk";
        let lease = &mut block.read.lease;
        self.validate(lease, workspace)?;
        let t = lease.rows();
        let sp = self.inject_spans(lease)?;
        self.check_block(lease, workspace, (sp.b, sp.flags), t)?;
        self.profile_tag = "inject";
        self.run_inject(lease, workspace, inject_commands(&sp, t)?, t)?;
        Ok(OriginalDeviceResidual { lease: block.read.lease })
    }
    pub fn inject_gr_fused<'weight, 'arena, 'loan>(
        &mut self,
        mut block: OriginalDeviceBlock<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        gamma: &'weight DeviceBuffer<'ctx>,
        epsilon: f32,
    ) -> Result<OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>> {
        self.profile_tag = "injectchk";
        let lease = &mut block.read.lease;
        self.validate(lease, workspace)?;
        if !epsilon.is_finite() || epsilon < 0. {
            return Err(Error::InvalidQwenShape);
        }
        let w = self.gamma_weight(lease, workspace, gamma)?;
        let t = lease.rows();
        let sp = self.inject_spans(lease)?;
        let fs = self.fused_spans(lease, w)?;
        self.check_block(lease, workspace, (sp.b, sp.flags), t)?;
        self.profile_tag = "injectf";
        self.run_inject_fused(lease, workspace, inject_fused_commands(&sp, &fs, epsilon, t)?, t)?;
        let residual = OriginalDeviceResidual { lease: block.read.lease };
        Ok(OriginalDeviceNormedResidual { residual, gamma, epsilon })
    }
    /// The norm weight of the residual width, checked against the lease and the workspace.
    fn gamma_weight(
        &self,
        lease: &OriginalPromptRows<'_, '_, 'ctx>,
        workspace: &NativeBatchWorkspace<'ctx>,
        gamma: &DeviceBuffer<'ctx>,
    ) -> Result<BufferHandle> {
        self.weight(lease, workspace, gamma, WeightExtent::new(self.shape()?.norm_bytes(), 4))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
