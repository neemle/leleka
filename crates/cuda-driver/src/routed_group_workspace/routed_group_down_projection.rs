//! The down projection of `RoutedGroupWorkspace`: admission of the down weights, buffer and scratch checks,
//! quantization and the column launches.
//! Apart from `routed_group_workspace.rs`, which holds the types and the gate/up side.

#[allow(unused_imports)]
use super::context::{check_table, reserve_pointers};
use super::{
    Context, DeviceBuffer, Error, FixedKernel, FixedOperation, NativeWeights, ProjectionKind, ProjectionShape,
    ProjectionSpec, Result, RoutedColumnsLoan, RoutedDownShape, RoutedFormat, RoutedGateUpQ8, RoutedGroupWorkspace,
    combine, ffi, projection_ranges, projection_shape,
};

/// The buffers of one grouped down projection: weights, hidden rows and output, by handle and size.
struct DownIo {
    handles: [ffi::BufferHandle; 3],
    sizes: [usize; 3],
}
/// The down kernel of a format.
fn down_operation(format: RoutedFormat) -> Result<FixedOperation> {
    match format {
        RoutedFormat::IQ4_NL => Ok(FixedOperation::GroupedDownIq4),
        RoutedFormat::Q2_0 => Ok(FixedOperation::GroupedDownQ2),
        _ => Err(Error::UnsupportedProjection),
    }
}
/// The kernel pair of a down projection: the common quantizer and the projector.
fn down_kernels(context: &Context<'_>, operation: FixedOperation) -> Result<(FixedKernel, FixedKernel)> {
    let guard = context.enter()?;
    let result = context
        .fixed_kernel(FixedOperation::CommonQuantize)
        .and_then(|q| context.fixed_kernel(operation).map(|p| (q, p)));
    combine(result, guard.finish())
}
/// The projection shape of the down weights, once the weight owner and the row counts fit it.
fn check_down_shape(
    weight_owner: &NativeWeights<'_, '_>,
    format: RoutedFormat,
    (total, hidden_bytes, output_bytes): (usize, usize, usize),
) -> Result<ProjectionShape> {
    let shape = projection_shape(ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 2560, columns: 640 })?;
    weight_owner.validate(
        ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 2560, columns: 640 },
        shape.weight_bytes,
    )?;
    if !(1..=64).contains(&total) || hidden_bytes != total * 2560 || output_bytes != total * 10240 {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(shape)
}
impl DownIo {
    /// projection_ranges checks one-column overlap; require full grouped extents.
    fn check_grouped_extents(&self) -> Result<()> {
        let (handles, sizes) = (self.handles, self.sizes);
        if handles[2].overlaps(sizes[2], handles[0], sizes[0]) || handles[2].overlaps(sizes[2], handles[1], sizes[1]) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    /// The Q8 scratch and the status flag overlap neither the buffers nor each other.
    fn check_scratch(&self, q8: ffi::BufferHandle, flag: ffi::BufferHandle, scratch_bytes: usize) -> Result<()> {
        q8.validate_projection_extent(scratch_bytes, 4)?;
        flag.validate_projection_extent(4, 4)?;
        for (h, n) in self.handles.into_iter().zip(self.sizes) {
            if q8.overlaps(scratch_bytes, h, n) || flag.overlaps(4, h, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if flag.overlaps(4, q8, scratch_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
}
impl RoutedGroupWorkspace<'_> {
    pub(in super::super) fn down_weight(
        &mut self,
        weight_owner: NativeWeights<'_, '_>,
        hidden: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        shape: RoutedDownShape,
    ) -> Result<()> {
        let RoutedDownShape { columns: total, format } = shape;
        let (operation, io) = self.admit_down(weight_owner, hidden, output, (total, format))?;
        let result = (|| {
            let (q8, flag) = self.down_scratch(&io, total * 720)?;
            let projector = self.quantize_down(operation, &io, (q8, flag), total)?;
            let mut args = ffi::ProjectionArguments::new(io.handles[0], q8, io.handles[2], 2560, 640);
            let guard = self.context.enter()?;
            let launch =
                self.context.driver.api.launch_grouped_projection(projector.function, 640, total as u32, &mut args);
            self.context.complete_launch(launch, args, guard)
        })();
        self.record(&result);
        result
    }
    /// Everything a down projection checks before it touches the device: the buffers, the kernel and the extents.
    fn admit_down(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        hidden: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        (total, format): (usize, RoutedFormat),
    ) -> Result<(FixedOperation, DownIo)> {
        self.validate()?;
        let weights = weight_owner.buffer()?;
        self.check_down_buffers([weights, hidden, output])?;
        let operation = down_operation(format)?;
        let shape = check_down_shape(&weight_owner, format, (total, hidden.bytes, output.bytes))?;
        let handles = [weights.handle.unwrap(), hidden.handle.unwrap(), output.handle.unwrap()];
        projection_ranges(ProjectionKind::Routed(format), &shape, handles)?;
        let io = DownIo { handles, sizes: [weights.bytes, hidden.bytes, output.bytes] };
        io.check_grouped_extents()?;
        Ok((operation, io))
    }
    /// Every buffer is disjoint from the workspace and has a valid extent.
    fn check_down_buffers(&self, buffers: [&DeviceBuffer<'_>; 3]) -> Result<()> {
        for buffer in buffers {
            self.disjoint(buffer)?;
            buffer.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(buffer.bytes, 4)?;
        }
        Ok(())
    }
    /// The Q8 scratch and the status flag: valid, and overlapping neither the buffers nor each other.
    fn down_scratch(&self, io: &DownIo, scratch_bytes: usize) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        let q8 = self.q8.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        let flag = self.status.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        io.check_scratch(q8, flag, scratch_bytes)?;
        Ok((q8, flag))
    }
    /// Reset the status, quantize the hidden rows to Q8 and check the status; the projector kernel.
    fn quantize_down(
        &mut self,
        operation: FixedOperation,
        io: &DownIo,
        (q8, flag): (ffi::BufferHandle, ffi::BufferHandle),
        total: usize,
    ) -> Result<FixedKernel> {
        let context = self.context;
        self.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0; 4])?;
        let (quantizer, projector) = down_kernels(context, operation)?;
        // 640 is a multiple of32: flattening columns preserves every Q8
        // block, lane schedule, scale/sum and per-column original order.
        let mut args = ffi::Q8QuantizeArguments::new(io.handles[1], q8, flag, (640 * total) as u32);
        let guard = context.enter()?;
        let launch =
            context.driver.api.launch_q8_quantize(quantizer.function, (640 * total).div_ceil(256) as u32, &mut args);
        context.complete_launch(launch, args, guard)?;
        let mut bytes = [0; 4];
        self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to(&mut bytes)?;
        if u32::from_le_bytes(bytes) != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(projector)
    }
}
impl<'ctx> RoutedGroupWorkspace<'ctx> {
    /// Inert minting: keep current role/weight/output admission inside projection.
    pub fn begin_columns<'ws, 'cols, 'activation>(
        &'ws mut self,
        columns: &'cols [&'cols RoutedGateUpQ8<'activation>],
    ) -> RoutedColumnsLoan<'ws, 'cols, 'activation, 'ctx> {
        RoutedColumnsLoan { workspace: self, columns, table_uploaded: false }
    }
}
impl RoutedColumnsLoan<'_, '_, '_, '_> {
    pub fn project_gate_up(
        &mut self,
        weights: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        self.gate_up_weight(NativeWeights::Raw(weights), output, format)
    }
    pub(in super::super) fn gate_up_weight(
        &mut self,
        weight_owner: NativeWeights<'_, '_>,
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        let columns = self.columns;
        let uploaded = &mut self.table_uploaded;
        let workspace = &mut *self.workspace;
        let (operation, io, table_handle) = workspace.admit_gate_up(weight_owner, output, columns.len(), format)?;
        let mut pointers = reserve_pointers(columns.len(), !*uploaded)?;
        workspace.check_columns(columns, &io, (!*uploaded).then_some(&mut pointers))?;
        let result = (|| {
            if !*uploaded {
                workspace.table.as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &pointers)?;
            }
            check_table(table_handle, columns.len() * 8, &io)?;
            // Initialization witnesses only this exact completed table upload.
            *uploaded = true;
            workspace.launch_gate_up(operation, (&io, table_handle), columns.len())
        })();
        workspace.record(&result);
        result
    }
}
