//! Moved out of the parent module by STRA-338: impl RoutedGroupWorkspace, impl RoutedGroupWorkspace, impl RoutedColumnsLoan.

#[allow(unused_imports)]
use super::*;


impl RoutedGroupWorkspace<'_> {
    pub(in super::super) fn down_weight(
        &mut self, weight_owner: NativeWeights<'_, '_>, hidden: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>, total: usize, format: RoutedFormat,
    ) -> Result<()> {
        self.validate()?;
        let context = self.context;
        let weights = weight_owner.buffer()?;
        for buffer in [weights, hidden, &*output] {
            self.disjoint(buffer)?;
            buffer.handle.ok_or(Error::ContextPoisoned)?.validate_projection_extent(buffer.bytes, 4)?;
        }
        let operation = match format {
            RoutedFormat::IQ4_NL => FixedOperation::GroupedDownIq4,
            RoutedFormat::Q2_0 => FixedOperation::GroupedDownQ2,
            _ => return Err(Error::UnsupportedProjection),
        };
        let shape = projection_shape(ProjectionSpec {
            kind: ProjectionKind::Routed(format),
            rows: 2560,
            columns: 640,
        })?;
        weight_owner.validate(
            ProjectionSpec {
                kind: ProjectionKind::Routed(format),
                rows: 2560,
                columns: 640,
            },
            shape.weight_bytes,
        )?;
        if !(1..=64).contains(&total)
            || hidden.bytes != total * 2560
            || output.bytes != total * 10240
        {
            return Err(Error::InvalidProjectionShape);
        }
        let handles = [
            weights.handle.unwrap(),
            hidden.handle.unwrap(),
            output.handle.unwrap(),
        ];
        projection_ranges(ProjectionKind::Routed(format), &shape, handles)?;
        // projection_ranges checks one-column overlap; require full grouped extents.
        if handles[2].overlaps(output.bytes, handles[0], weights.bytes)
            || handles[2].overlaps(output.bytes, handles[1], hidden.bytes)
        {
            return Err(Error::OutputAliasesInput);
        }
        let scratch_bytes = total * 720;
        let result = (|| {
            let q8 = self.q8.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
            let flag = self.status.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
            q8.validate_projection_extent(scratch_bytes, 4)?;
            flag.validate_projection_extent(4, 4)?;
            for (h, n) in [
                (handles[0], weights.bytes),
                (handles[1], hidden.bytes),
                (handles[2], output.bytes),
            ] {
                if q8.overlaps(scratch_bytes, h, n) || flag.overlaps(4, h, n) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            if flag.overlaps(4, q8, scratch_bytes) {
                return Err(Error::OutputAliasesInput);
            }
            self.status.as_mut().ok_or(Error::ContextPoisoned)?.copy_from(&[0; 4])?;
            let (quantizer, projector) = {
                let guard = context.enter()?;
                let result = context
                    .fixed_kernel(FixedOperation::CommonQuantize)
                    .and_then(|q| context.fixed_kernel(operation).map(|p| (q, p)));
                combine(result, guard.finish())?
            };
            // 640 is a multiple of32: flattening columns preserves every Q8
            // block, lane schedule, scale/sum and per-column original order.
            let mut args =
                ffi::Q8QuantizeArguments::new(handles[1], q8, flag, (640 * total) as u32);
            let guard = context.enter()?;
            let launch = context.driver.api.launch_q8_quantize(
                quantizer.function,
                (640 * total).div_ceil(256) as u32,
                &mut args,
            );
            context.complete_launch(launch, args, guard)?;
            let mut bytes = [0; 4];
            self.status.as_ref().ok_or(Error::ContextPoisoned)?.copy_to(&mut bytes)?;
            if u32::from_le_bytes(bytes) != 0 {
                return Err(Error::InvalidQ8Activation);
            }
            let mut args = ffi::ProjectionArguments::new(handles[0], q8, handles[2], 2560, 640);
            let guard = context.enter()?;
            let launch = context.driver.api.launch_grouped_projection(
                projector.function,
                640,
                total as u32,
                &mut args,
            );
            context.complete_launch(launch, args, guard)
        })();
        self.record(&result);
        result
    }
}
impl<'ctx> RoutedGroupWorkspace<'ctx> {
    /// Inert minting: keep current role/weight/output admission inside projection.
    pub fn begin_columns<'ws, 'cols, 'activation>(
        &'ws mut self, columns: &'cols [&'cols RoutedGateUpQ8<'activation>],
    ) -> RoutedColumnsLoan<'ws, 'cols, 'activation, 'ctx> {
        RoutedColumnsLoan { workspace: self, columns, table_uploaded: false }
    }
}
impl RoutedColumnsLoan<'_, '_, '_, '_> {
    pub fn project_gate_up(
        &mut self, weights: &DeviceBuffer<'_>, output: &mut DeviceBuffer<'_>, format: RoutedFormat,
    ) -> Result<()> {
        self.gate_up_weight(NativeWeights::Raw(weights), output, format)
    }
    pub(in super::super) fn gate_up_weight(
        &mut self, weight_owner: NativeWeights<'_, '_>, output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        let columns = self.columns;
        let uploaded = &mut self.table_uploaded;
        let workspace = &mut *self.workspace;
        workspace.validate()?;
        let context = workspace.context;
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
        workspace.disjoint(weights)?;
        workspace.disjoint(output)?;
        let table_handle = workspace.table.as_ref().ok_or(Error::ContextPoisoned)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut pointers = Vec::new();
        if !*uploaded {
            pointers.try_reserve_exact(columns.len() * 8)
                .map_err(|_| Error::BudgetExceeded)?;
        }
        for column in columns {
            let scratch = column.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            for buffer in [column.activation, scratch] {
                if !std::ptr::eq(context, buffer.context) {
                    return Err(Error::ContextMismatch);
                }
                workspace.disjoint(buffer)?;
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
            if !*uploaded {
                pointers.extend_from_slice(
                    &scratch.handle.ok_or(Error::ContextPoisoned)?.qwen_address().to_le_bytes(),
                );
            }
        }
        let result = (|| {
            if !*uploaded {
                workspace.table.as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0, &pointers)?;
            }
            let table_bytes = columns.len() * 8;
            table_handle.validate_projection_extent(table_bytes, 8)?;
            if table_handle.overlaps(table_bytes, out, output.bytes)
                || table_handle.overlaps(table_bytes, weight, weights.bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
            // Initialization witnesses only this exact completed table upload.
            *uploaded = true;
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
        workspace.record(&result);
        result
    }
}
