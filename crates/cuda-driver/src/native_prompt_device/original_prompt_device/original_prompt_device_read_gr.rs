//! Public entry points of the GR read phase for a plain residual and for an already normed one; they check the
//! gamma/epsilon pairing and delegate to read_gr_impl, which owns the plan and launch.

use super::{
    DeviceBuffer, Error, GrNormRequest, NativeBatchWorkspace, OriginalDeviceGrRead, OriginalDeviceNormedResidual,
    OriginalDeviceResidual, OriginalPromptDevice, Result,
};

impl<'ctx> OriginalPromptDevice<'ctx> {
    pub fn read_gr<'arena, 'loan>(
        &mut self,
        residual: OriginalDeviceResidual<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        self.read_gr_impl(residual, workspace, weights, GrNormRequest { epsilon, is_normed: false })
    }
    pub fn read_gr_normed<'weight, 'arena, 'loan>(
        &mut self,
        normed: OriginalDeviceNormedResidual<'weight, 'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 4],
        epsilon: f32,
    ) -> Result<OriginalDeviceGrRead<'arena, 'loan, 'ctx>> {
        if !std::ptr::eq(normed.gamma, weights[0]) || normed.epsilon.to_bits() != epsilon.to_bits() {
            return Err(Error::InvalidQwenShape);
        }
        self.read_gr_impl(normed.residual, workspace, weights, GrNormRequest { epsilon, is_normed: true })
    }
}
