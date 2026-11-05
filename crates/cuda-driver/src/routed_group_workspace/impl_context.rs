//! Moved out of the parent module by STRA-338: impl Context, impl RoutedGroupWorkspace, impl Drop_for_RoutedGroupWorkspace, impl RoutedGroupWorkspace.

#[allow(unused_imports)]
use super::*;

impl<'ctx> Context<'ctx> {
    pub fn routed_group_workspace(&'ctx self) -> Result<RoutedGroupWorkspace<'ctx>> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if self.allocated.get().checked_add(ALLOCATED_BYTES).is_none_or(|n| n > self.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = RoutedGroupWorkspace {
            context: self, table: None, q8: None, status: None, failed: false,
        };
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
        [&self.table, &self.q8, &self.status].into_iter()
            .filter_map(Option::as_ref).map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool { self.failed || self.context.is_poisoned() }
    pub(super) fn validate(&self) -> Result<()> {
        if self.is_failed() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let buffers = [self.table.as_ref(), self.q8.as_ref(), self.status.as_ref()];
        let mut handles: [Option<(ffi::BufferHandle, usize)>; 3] = [None; 3];
        for (index, (buffer, (bytes, alignment))) in buffers.into_iter().zip([(TABLE_BYTES, 8), (Q8_BYTES, 4), (4, 4)]).enumerate() {
            let buffer = buffer.ok_or(Error::ContextPoisoned)?;
            if !std::ptr::eq(buffer.context, self.context) { return Err(Error::ContextMismatch); }
            if buffer.bytes != bytes { return Err(Error::InvalidProjectionShape); }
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
        if !std::ptr::eq(source.context, self.context) { return Err(Error::ContextMismatch); }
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
        &mut self, weights: &DeviceBuffer<'_>, columns: &[&RoutedGateUpQ8<'_>],
        output: &mut DeviceBuffer<'_>, format: RoutedFormat,
    ) -> Result<()> {
        self.gate_up_weight(NativeWeights::Raw(weights), columns, output, format)
    }
    pub fn project_down_columns(
        &mut self, weights: &DeviceBuffer<'_>, hidden: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>, total: usize, format: RoutedFormat,
    ) -> Result<()> {
        self.down_weight(NativeWeights::Raw(weights), hidden, output, total, format)
    }
    pub fn close(mut self) -> Result<()> { self.release() }
    pub(super) fn release(&mut self) -> Result<()> {
        let mut result = Ok(());
        for slot in [&mut self.status, &mut self.q8, &mut self.table] {
            if let Some(buffer) = slot.take() {
                let released = buffer.release();
                if released.is_err() { self.context.poisoned.set(true); }
                result = combine(result, released);
            }
        }
        result
    }
}
impl Drop for RoutedGroupWorkspace<'_> {
    fn drop(&mut self) { let _ = self.release(); }
}

impl RoutedGroupWorkspace<'_> {
    pub(in super::super) fn gate_up_weight(
        &mut self, weight_owner: NativeWeights<'_, '_>,
        columns: &[&RoutedGateUpQ8<'_>], output: &mut DeviceBuffer<'_>, format: RoutedFormat,
    ) -> Result<()> {
        self.validate()?;
        let context = self.context;
        let weights = weight_owner.buffer()?;
        if context.poisoned.get() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let operation = match format {
            RoutedFormat::IQ3_XXS => FixedOperation::GroupedIq3,
            RoutedFormat::IQ2_S => FixedOperation::GroupedIq2,
            RoutedFormat::IQ3_S if columns.len() > 1 => FixedOperation::GroupedIq3SNc4,
            RoutedFormat::IQ3_S => FixedOperation::GroupedIq3S,
            RoutedFormat::IQ4_XS if columns.len() > 1 => FixedOperation::GroupedIq4XsNc4,
            RoutedFormat::IQ4_XS => FixedOperation::GroupedIq4Xs,
            _ => return Err(Error::UnsupportedProjection),
        };
        if !(1..=64).contains(&columns.len()) {
            return Err(Error::InvalidProjectionShape);
        }
        let shape = projection_shape(ProjectionSpec {
            kind: ProjectionKind::Routed(format),
            rows: 640,
            columns: 2560,
        })?;
        weight_owner.validate(
            ProjectionSpec {
                kind: ProjectionKind::Routed(format),
                rows: 640,
                columns: 2560,
            },
            shape.weight_bytes,
        )?;
        if output.bytes != columns.len() * 2560 {
            return Err(Error::InvalidProjectionShape);
        }
        if !std::ptr::eq(context, weights.context) || !std::ptr::eq(context, output.context) {
            return Err(Error::ContextMismatch);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let out = output.handle.ok_or(Error::ContextPoisoned)?;
        weight.validate_projection_extent(
            shape.weight_bytes,
            ProjectionKind::Routed(format).weight_alignment(),
        )?;
        out.validate_projection_extent(output.bytes, 4)?;
        if out.overlaps(output.bytes, weight, weights.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        self.disjoint(weights)?;
        self.disjoint(output)?;
        let table_handle = self.table.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(columns.len() * 8)
            .map_err(|_| Error::BudgetExceeded)?;
        for column in columns {
            let scratch = column.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            for buffer in [column.activation, scratch] {
                if !std::ptr::eq(context, buffer.context) {
                    return Err(Error::ContextMismatch);
                }
                self.disjoint(buffer)?;
                let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
                handle.validate_projection_extent(buffer.bytes, 4)?;
                if out.overlaps(output.bytes, handle, buffer.bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            if column.activation.bytes != 10240
                || scratch.bytes != 2880
                || context.common_quantizer.get().is_none()
            {
                return Err(Error::InvalidProjectionShape);
            }
            pointers.extend_from_slice(
                &scratch
                    .handle
                    .ok_or(Error::ContextPoisoned)?
                    .qwen_address()
                    .to_le_bytes(),
            );
        }
        let result = (|| {
            self.table.as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &pointers)?;
            table_handle.validate_projection_extent(pointers.len(), 8)?;
            if table_handle.overlaps(pointers.len(), out, output.bytes)
                || table_handle.overlaps(pointers.len(), weight, weights.bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
            let kernel = {
                let guard = context.enter()?;
                let kernel = match context.fixed_kernel(operation) {
                    Ok(value) => value,
                    Err(error) => return combine(Err(error), guard.finish()),
                };
                combine(Ok(kernel), guard.finish())?
            };
            let mut arguments = ffi::ProjectionArguments::new(weight, table_handle, out, 640, 2560);
            let guard = context.enter()?;
            let launch = context.driver.api.launch_grouped_projection(
                kernel.function,
                160,
                columns.len() as u32,
                &mut arguments,
            );
            context.complete_launch(launch, arguments, guard)
        })();
        self.record(&result);
        result
    }
}
