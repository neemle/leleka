//! Native-path entry points of MmqWeights (Q8_1 quantize, gate/up and down column projections) and the close/Drop
//! implementations of MmqExperiment and MmqWeights, which release the loaded modules and device weight buffers.

use super::{
    DeviceBuffer, DownColumns, Error, Layout, MmqExperiment, MmqFormat, MmqWeights, NativeWeights, ProjectionKind,
    ProjectionSpec, Result, RoutedColumnsLoan, RoutedFormat, RoutedGateUpQ8, RoutedGroupWorkspace,
};

impl Drop for MmqExperiment<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> MmqWeights<'ctx> {
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.as_ref().map_or(0, |b| b.bytes)
    }
    pub(crate) fn native_buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.context.is_poisoned() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != self.native_layout()?.weight || b.handle.is_none() {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(b)
    }
    pub(crate) fn native_layout(&self) -> Result<Layout> {
        self.format.layout(1)
    }
    pub(crate) fn native_spec(&self) -> ProjectionSpec {
        let (format, rows, columns) = match self.format {
            MmqFormat::Iq3XxsGateUp => (RoutedFormat::IQ3_XXS, 640, 2560),
            MmqFormat::Iq2SGateUp => (RoutedFormat::IQ2_S, 640, 2560),
            MmqFormat::Iq4NlDown => (RoutedFormat::IQ4_NL, 2560, 640),
            MmqFormat::Q2Down => (RoutedFormat::Q2_0, 2560, 640),
            MmqFormat::Iq3SGateUp => (RoutedFormat::IQ3_S, 640, 2560),
            MmqFormat::Iq4XsGateUp => (RoutedFormat::IQ4_XS, 640, 2560),
            MmqFormat::Iq4NlGateUp => (RoutedFormat::IQ4_NL, 640, 2560),
            // Only the grouped prompt path takes these; it builds no `MmqWeights`, so no owner has one of them.
            MmqFormat::Iq2XxsGateUp
            | MmqFormat::Iq2XsGateUp
            | MmqFormat::Iq3XxsDown
            | MmqFormat::Iq3SDown
            | MmqFormat::Iq2SDown
            | MmqFormat::Iq1MGateUp
            | MmqFormat::Q8GateUp
            | MmqFormat::Q8Down
            | MmqFormat::TrellisGateUp
            | MmqFormat::TrellisDown => unreachable!("a grouped-path format has no native dual owner"),
        };
        ProjectionSpec { kind: ProjectionKind::Routed(format), rows, columns }
    }
    pub(super) fn native_format(&self) -> RoutedFormat {
        match self.native_spec().kind {
            ProjectionKind::Routed(r) => r,
            _ => unreachable!(),
        }
    }
    pub fn native_q8_1(&self, input: &DeviceBuffer<'_>, out: &mut DeviceBuffer<'_>) -> Result<()> {
        self.context.project_q8_1_weight(NativeWeights::Dual(self), input, out, self.native_spec())
    }
    pub fn native_gate_up_prepared(&self, prepared: &RoutedGateUpQ8<'_>, out: &mut DeviceBuffer<'_>) -> Result<()> {
        self.context.project_routed_gate_up_prepared_weight(
            NativeWeights::Dual(self),
            prepared,
            out,
            self.native_format(),
        )
    }
    pub fn native_gate_up_columns(&self, prepared: &[&RoutedGateUpQ8<'_>], out: &mut DeviceBuffer<'_>) -> Result<()> {
        self.context.project_routed_gate_up_columns_weight(
            NativeWeights::Dual(self),
            prepared,
            out,
            self.native_format(),
        )
    }
    pub fn native_down_columns(
        &self,
        hidden: &DeviceBuffer<'_>,
        tokens: u32,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.context.project_routed_down_columns_weight(
            NativeWeights::Dual(self),
            hidden,
            out,
            DownColumns { total: tokens as usize, format: self.native_format() },
        )
    }

    /// Real private Dual weight admission against one exact borrowed column loan.
    pub fn native_gate_up_columns_loan(
        &self,
        loan: &mut RoutedColumnsLoan<'_, '_, '_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        loan.gate_up_weight(NativeWeights::Dual(self), out, self.native_format())
    }

    /// Explicit fixed transport workspace; original native API remains unchanged.
    pub fn native_gate_up_columns_in(
        &self,
        workspace: &mut RoutedGroupWorkspace<'_>,
        prepared: &[&RoutedGateUpQ8<'_>],
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        workspace.gate_up_weight(NativeWeights::Dual(self), prepared, out, self.native_format())
    }
    pub fn native_down_columns_in(
        &self,
        workspace: &mut RoutedGroupWorkspace<'_>,
        hidden: &DeviceBuffer<'_>,
        tokens: u32,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        workspace.down_weight(
            NativeWeights::Dual(self),
            hidden,
            out,
            crate::RoutedDownShape { columns: tokens as usize, format: self.native_format() },
        )
    }

    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if let Some(b) = self.buffer.take() {
            let r = b.release();
            if r.is_err() {
                self.context.poisoned.set(true)
            }
            r
        } else {
            Ok(())
        }
    }
}
impl Drop for MmqWeights<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
