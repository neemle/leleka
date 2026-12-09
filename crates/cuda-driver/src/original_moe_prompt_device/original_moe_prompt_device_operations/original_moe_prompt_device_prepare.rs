//! MoE prepare phase: validates the GR-read rows against the device, runs the router and grouping commands and builds
//! the per-layer route plan (expert order and counts) that the layer then executes; also the explicit close.

use super::prepare_phases::MOE_NAMES;
use super::{
    DeviceBuffer, Error, NativeBatchWorkspace, OriginalDeviceGrRead, OriginalMoePromptDevice, OriginalMoePromptLayer,
    Result, SharedExpertLayout, route_plan,
};

impl<'ctx> OriginalMoePromptDevice<'ctx> {
    /// Weights are the actual router, shared scalar gate, shared gate/up/down.
    /// Runtime authenticates their binding/role; driver admits their whole owners.
    pub fn prepare<'program, 'arena, 'loan>(
        &'program mut self,
        read: OriginalDeviceGrRead<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        weights: [&DeviceBuffer<'_>; 5],
        layout: SharedExpertLayout,
    ) -> Result<OriginalMoePromptLayer<'program, 'arena, 'loan, 'ctx>> {
        let SharedExpertLayout { formats, has_low_half: low } = layout;
        if !read.context_matches(self.context) || read.rows() == 0 || read.rows() > self.capacity {
            return Err(Error::ContextMismatch);
        }
        let rows = read.lease();
        let t = rows.rows();
        workspace.validate_context(self.context)?;
        let (sp, mw) = self.moe_inputs(rows, workspace, weights, (formats, low))?;
        let commands = self.moe_commands((&sp, &mw), formats, t)?;
        self.run(workspace, commands, &MOE_NAMES)?;
        let raw = self.read_route_ids(sp.ids, t)?;
        let plan = route_plan(&raw, t, self.widths)?;
        Ok(OriginalMoePromptLayer::new(self, read, plan))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
