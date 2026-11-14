//! Routed grouped-projection workspace: creation under the context budget, ownership and validation of its table,
//! Q8 and status buffers, the gate/up and down column projections with their admission checks, and release.

use super::{
    ALLOCATED_BYTES, Context, DeviceBuffer, Error, FixedKernel, FixedOperation, NativeWeights, ProjectionKind,
    ProjectionSpec, Q8_BYTES, Result, RoutedDownShape, RoutedFormat, RoutedGateUpQ8, RoutedGroupWorkspace, TABLE_BYTES,
    combine, ffi, projection_shape,
};

impl<'ctx> Context<'ctx> {
    pub fn routed_group_workspace(&'ctx self) -> Result<RoutedGroupWorkspace<'ctx>> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if self.allocated.get().checked_add(ALLOCATED_BYTES).is_none_or(|n| n > self.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = RoutedGroupWorkspace { context: self, table: None, q8: None, status: None, failed: false };
        let operation = (|| {
            owner.table = Some(self.allocate(TABLE_BYTES)?);
            owner.q8 = Some(self.allocate(Q8_BYTES)?);
            owner.status = Some(self.allocate(4)?);
            owner.validate()?;
            Ok(())
        })();
        match operation {
            Ok(()) => Ok(owner),
            Err(primary) => combine(Err(primary), owner.release()),
        }
    }
}
impl RoutedGroupWorkspace<'_> {
    pub fn allocated_bytes(&self) -> usize {
        [&self.table, &self.q8, &self.status].into_iter().filter_map(Option::as_ref).map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(super) fn validate(&self) -> Result<()> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let buffers = [self.table.as_ref(), self.q8.as_ref(), self.status.as_ref()];
        let mut handles: [Option<(ffi::BufferHandle, usize)>; 3] = [None; 3];
        for (index, (buffer, (bytes, alignment))) in
            buffers.into_iter().zip([(TABLE_BYTES, 8), (Q8_BYTES, 4), (4, 4)]).enumerate()
        {
            let buffer = buffer.ok_or(Error::ContextPoisoned)?;
            if !std::ptr::eq(buffer.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.bytes != bytes {
                return Err(Error::InvalidProjectionShape);
            }
            let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
            handle.validate_projection_extent(bytes, alignment)?;
            if handles.iter().flatten().any(|&(prior, size)| handle.overlaps(bytes, prior, size)) {
                return Err(Error::OutputAliasesInput);
            }
            handles[index] = Some((handle, bytes));
        }
        Ok(())
    }
    pub(super) fn disjoint(&self, source: &DeviceBuffer<'_>) -> Result<()> {
        if !std::ptr::eq(source.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        let input = source.handle.ok_or(Error::ContextPoisoned)?;
        for buffer in [self.table.as_ref(), self.q8.as_ref(), self.status.as_ref()] {
            let buffer = buffer.ok_or(Error::ContextPoisoned)?;
            if input.overlaps(source.bytes, buffer.handle.ok_or(Error::ContextPoisoned)?, buffer.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    pub(super) fn record(&mut self, result: &Result<()>) {
        // Shapes and host allocations refuse before/without uncertain commands;
        // a drained numerical Q8 refusal is reusable after the next status reset.
        if result.as_ref().is_err_and(|e| !matches!(e, Error::HostAllocation | Error::InvalidQ8Activation)) {
            self.failed = true;
            self.context.poisoned.set(true);
        }
    }
    pub fn project_gate_up_columns(
        &mut self,
        weights: &DeviceBuffer<'_>,
        columns: &[&RoutedGateUpQ8<'_>],
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        self.gate_up_weight(NativeWeights::Raw(weights), columns, output, format)
    }
    /// The grouped down projection of the `hidden` columns through the raw `weights` into `output`.
    pub fn project_down_columns(
        &mut self,
        weights: &DeviceBuffer<'_>,
        hidden: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        shape: RoutedDownShape,
    ) -> Result<()> {
        self.down_weight(NativeWeights::Raw(weights), hidden, output, shape)
    }
    pub fn close(mut self) -> Result<()> {
        self.release()
    }
    pub(super) fn release(&mut self) -> Result<()> {
        let mut result = Ok(());
        for slot in [&mut self.status, &mut self.q8, &mut self.table] {
            if let Some(buffer) = slot.take() {
                let released = buffer.release();
                if released.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, released);
            }
        }
        result
    }
}
impl Drop for RoutedGroupWorkspace<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// The buffers one grouped gate/up projection reads and writes, by handle and size.
pub(super) struct GateUpIo {
    weight: ffi::BufferHandle,
    weight_bytes: usize,
    out: ffi::BufferHandle,
    out_bytes: usize,
}
/// The kernel of a gate/up format (the four-column variants from two columns on), once the column count fits.
fn gate_up_operation(format: RoutedFormat, columns: usize) -> Result<FixedOperation> {
    let operation = match format {
        RoutedFormat::IQ3_XXS => FixedOperation::GroupedIq3,
        RoutedFormat::IQ2_S => FixedOperation::GroupedIq2,
        RoutedFormat::IQ3_S if columns > 1 => FixedOperation::GroupedIq3SNc4,
        RoutedFormat::IQ3_S => FixedOperation::GroupedIq3S,
        RoutedFormat::IQ4_XS if columns > 1 => FixedOperation::GroupedIq4XsNc4,
        RoutedFormat::IQ4_XS => FixedOperation::GroupedIq4Xs,
        _ => return Err(Error::UnsupportedProjection),
    };
    if !(1..=64).contains(&columns) {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(operation)
}
/// The weight bytes of the gate/up shape, once the weight owner and the output size fit it.
fn gate_up_weight_bytes(
    weight_owner: &NativeWeights<'_, '_>,
    output_bytes: usize,
    (columns, format): (usize, RoutedFormat),
) -> Result<usize> {
    let shape = projection_shape(ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 640, columns: 2560 })?;
    weight_owner.validate(
        ProjectionSpec { kind: ProjectionKind::Routed(format), rows: 640, columns: 2560 },
        shape.weight_bytes,
    )?;
    if output_bytes != columns * 2560 {
        return Err(Error::InvalidProjectionShape);
    }
    Ok(shape.weight_bytes)
}
/// A fixed kernel, resolved inside the context.
fn resolve_kernel(context: &Context<'_>, operation: FixedOperation) -> Result<FixedKernel> {
    let guard = context.enter()?;
    let kernel = match context.fixed_kernel(operation) {
        Ok(value) => value,
        Err(error) => return combine(Err(error), guard.finish()),
    };
    combine(Ok(kernel), guard.finish())
}
/// The table of column pointers must overlap neither the weights nor the output.
pub(super) fn check_table(table: ffi::BufferHandle, table_bytes: usize, io: &GateUpIo) -> Result<()> {
    table.validate_projection_extent(table_bytes, 8)?;
    if table.overlaps(table_bytes, io.out, io.out_bytes) || table.overlaps(table_bytes, io.weight, io.weight_bytes) {
        return Err(Error::OutputAliasesInput);
    }
    Ok(())
}
/// A pointer table of `columns` entries, reserved when `needed`.
pub(super) fn reserve_pointers(columns: usize, needed: bool) -> Result<Vec<u8>> {
    let mut pointers = Vec::new();
    if needed {
        pointers.try_reserve_exact(columns * 8).map_err(|_| Error::BudgetExceeded)?;
    }
    Ok(pointers)
}
impl RoutedGroupWorkspace<'_> {
    pub(in super::super) fn gate_up_weight(
        &mut self,
        weight_owner: NativeWeights<'_, '_>,
        columns: &[&RoutedGateUpQ8<'_>],
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        let (operation, io, table_handle) = self.admit_gate_up(weight_owner, output, columns.len(), format)?;
        let mut pointers = reserve_pointers(columns.len(), true)?;
        self.check_columns(columns, &io, Some(&mut pointers))?;
        let result = (|| {
            self.table.as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &pointers)?;
            check_table(table_handle, pointers.len(), &io)?;
            self.launch_gate_up(operation, (&io, table_handle), columns.len())
        })();
        self.record(&result);
        result
    }
    /// Everything a gate/up projection checks before it touches the device: the kernel, the buffers and the table.
    pub(super) fn admit_gate_up(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        output: &DeviceBuffer<'_>,
        columns: usize,
        format: RoutedFormat,
    ) -> Result<(FixedOperation, GateUpIo, ffi::BufferHandle)> {
        self.validate()?;
        let weights = weight_owner.buffer()?;
        if self.context.poisoned.get() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let operation = gate_up_operation(format, columns)?;
        let shape_bytes = gate_up_weight_bytes(&weight_owner, output.bytes, (columns, format))?;
        let io = self.gate_up_handles(weights, output, shape_bytes, format)?;
        Ok((operation, io, self.table_handle()?))
    }
    fn table_handle(&self) -> Result<ffi::BufferHandle> {
        self.table.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)
    }
    /// The handles of the weights and the output, once both belong to the context, have their extents and
    /// overlap neither each other nor the workspace.
    fn gate_up_handles(
        &self,
        weights: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        shape_bytes: usize,
        format: RoutedFormat,
    ) -> Result<GateUpIo> {
        if !std::ptr::eq(self.context, weights.context) || !std::ptr::eq(self.context, output.context) {
            return Err(Error::ContextMismatch);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let out = output.handle.ok_or(Error::ContextPoisoned)?;
        weight.validate_projection_extent(shape_bytes, ProjectionKind::Routed(format).weight_alignment())?;
        out.validate_projection_extent(output.bytes, 4)?;
        if out.overlaps(output.bytes, weight, weights.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        self.disjoint(weights)?;
        self.disjoint(output)?;
        Ok(GateUpIo { weight, weight_bytes: weights.bytes, out, out_bytes: output.bytes })
    }
    /// Every column's activation and scratch belong to the context and overlap neither the output nor the workspace;
    /// the scratch addresses are appended to `pointers` when it is given.
    pub(super) fn check_columns(
        &self,
        columns: &[&RoutedGateUpQ8<'_>],
        io: &GateUpIo,
        mut pointers: Option<&mut Vec<u8>>,
    ) -> Result<()> {
        for column in columns {
            let scratch = column.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            for buffer in [column.activation, scratch] {
                self.check_column_buffer(buffer, io)?;
            }
            if column.activation.bytes != 10240
                || scratch.bytes != 2880
                || self.context.common_quantizer.get().is_none()
            {
                return Err(Error::InvalidProjectionShape);
            }
            if let Some(pointers) = pointers.as_deref_mut() {
                pointers.extend_from_slice(&scratch.handle.ok_or(Error::ContextPoisoned)?.qwen_address().to_le_bytes());
            }
        }
        Ok(())
    }
    fn check_column_buffer(&self, buffer: &DeviceBuffer<'_>, io: &GateUpIo) -> Result<()> {
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        self.disjoint(buffer)?;
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        if io.out.overlaps(io.out_bytes, handle, buffer.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    /// Resolve the kernel inside the context and launch the grouped projection over the pointer table.
    pub(super) fn launch_gate_up(
        &self,
        operation: FixedOperation,
        (io, table_handle): (&GateUpIo, ffi::BufferHandle),
        columns: usize,
    ) -> Result<()> {
        let context = self.context;
        let kernel = resolve_kernel(context, operation)?;
        let mut arguments = ffi::ProjectionArguments::new(io.weight, table_handle, io.out, 640, 2560);
        let guard = context.enter()?;
        let launch = context.driver.api.launch_grouped_projection(kernel.function, 160, columns as u32, &mut arguments);
        context.complete_launch(launch, arguments, guard)
    }
}
