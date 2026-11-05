//! Moved out of the parent module by STRA-338: impl Context (4).

#[allow(unused_imports)]
use super::*;

impl Context<'_> {
    pub(super) fn project_routed_gate_up_prepared_weight(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        prepared: &RoutedGateUpQ8<'_>,
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        let weights = weight_owner.buffer()?;
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let scratch = prepared.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        for buffer in [weights, prepared.activation, scratch, output] {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.handle.is_none() {
                return Err(Error::ContextPoisoned);
            }
        }
        if !matches!(
            format,
            RoutedFormat::IQ3_XXS
                | RoutedFormat::IQ3_S
                | RoutedFormat::IQ2_S
                | RoutedFormat::IQ4_XS
        ) {
            return Err(Error::UnsupportedProjection);
        }
        let kind = ProjectionKind::Routed(format);
        if !ffi::projection_available(kind) {
            return Err(Error::UnsupportedProjection);
        }
        let shape = projection_shape(ProjectionSpec {
            kind,
            rows: 640,
            columns: 2560,
        })?;
        weight_owner.validate(
            ProjectionSpec {
                kind,
                rows: 640,
                columns: 2560,
            },
            shape.weight_bytes,
        )?;
        if prepared.activation.bytes != shape.activation_bytes
            || scratch.bytes != shape.scratch_bytes
            || output.bytes != shape.output_bytes
        {
            return Err(Error::InvalidProjectionShape);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let original = prepared.activation.handle.ok_or(Error::ContextPoisoned)?;
        let quantized = scratch.handle.ok_or(Error::ContextPoisoned)?;
        let out = output.handle.ok_or(Error::ContextPoisoned)?;
        projection_ranges(kind, &shape, [weight, original, out])?;
        if out.overlaps(shape.output_bytes, weight, weights.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        quantized.validate_projection_extent(shape.scratch_bytes, 4)?;
        if out.overlaps(shape.output_bytes, quantized, shape.scratch_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        // Private construction used this Context's exact CommonQuantize slot.
        // The immutable Context borrow prevents teardown/profile replacement.
        if self.common_quantizer.get().is_none() {
            return Err(Error::InvalidDriverValue("prepared quantizer cache"));
        }
        // All device storage is already charged. No unused scratch/status
        // precharge is imposed on each prepared projection.
        if self.allocated.get() > self.budget {
            return Err(Error::BudgetExceeded);
        }
        let kernel = {
            let guard = self.enter()?;
            let kernels = match self.common_kernels(kind) {
                Ok(kernels) => kernels,
                Err(error) => return combine(Err(error), guard.finish()),
            };
            combine(Ok(kernels.1), guard.finish())?
        };
        let mut arguments =
            ffi::ProjectionArguments::new(weight, quantized, out, shape.rows, shape.columns);
        let guard = self.enter()?;
        let launch =
            self.driver
                .api
                .launch_projection(kernel, shape.projection_grid, &mut arguments);
        self.complete_launch(launch, arguments, guard)
    }

    pub(super) fn projection_admission_weight(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        activation: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        spec: ProjectionSpec,
    ) -> Result<(ProjectionShape, [ffi::BufferHandle; 3], usize)> {
        let weights = weight_owner.buffer()?;
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for buffer in [weights, activation, output] {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.handle.is_none() {
                return Err(Error::ContextPoisoned);
            }
        }
        if !ffi::projection_available(spec.kind) {
            return Err(Error::UnsupportedProjection);
        }
        let shape = projection_shape(spec)?;
        weight_owner.validate(spec, shape.weight_bytes)?;
        if activation.bytes != shape.activation_bytes || output.bytes != shape.output_bytes {
            return Err(Error::InvalidProjectionShape);
        }
        let handles = [
            weights.handle.ok_or(Error::ContextPoisoned)?,
            activation.handle.ok_or(Error::ContextPoisoned)?,
            output.handle.ok_or(Error::ContextPoisoned)?,
        ];
        projection_ranges(spec.kind, &shape, handles)?;
        if handles[2].overlaps(output.bytes, handles[0], weights.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        let temporary_bytes = shape.temporary_bytes;
        let total = self
            .allocated
            .get()
            .checked_add(temporary_bytes)
            .ok_or(Error::BudgetExceeded)?;
        if total > self.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok((shape, handles, temporary_bytes))
    }
    pub(super) fn q5_k_admission(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        dimensions: Q5KProjectionShape,
    ) -> Result<(Q5KShape, [ffi::BufferHandle; 3], usize)> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, weights.context)
            || !std::ptr::eq(self, activation.context)
            || !std::ptr::eq(self, output.context)
        {
            return Err(Error::ContextMismatch);
        }
        let shape = q5_k_shape(dimensions.rows, dimensions.columns)?;
        if weights.bytes != shape.weight_bytes
            || activation.bytes != shape.activation_bytes
            || output.bytes != shape.output_bytes
        {
            return Err(Error::InvalidQ5KProjectionShape);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let activation = activation.handle.ok_or(Error::ContextPoisoned)?;
        let output = output.handle.ok_or(Error::ContextPoisoned)?;
        if output == weight || output == activation {
            return Err(Error::OutputAliasesInput);
        }
        weight
            .validate_extent(shape.weight_bytes)
            .map_err(|_| Error::InvalidQ5KProjectionShape)?;
        activation
            .validate_extent(shape.activation_bytes)
            .map_err(|_| Error::InvalidQ5KProjectionShape)?;
        output
            .validate_extent(shape.output_bytes)
            .map_err(|_| Error::InvalidQ5KProjectionShape)?;
        let temporary_bytes = shape
            .scratch_bytes
            .checked_add(4)
            .ok_or(Error::BudgetExceeded)?;
        Ok((shape, [weight, activation, output], temporary_bytes))
    }

    pub(super) fn q6_k_admission(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        dimensions: Q6KProjectionShape,
    ) -> Result<(Q6KShape, [ffi::BufferHandle; 3], usize)> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, weights.context)
            || !std::ptr::eq(self, activation.context)
            || !std::ptr::eq(self, output.context)
        {
            return Err(Error::ContextMismatch);
        }
        let shape = q6_k_shape(dimensions.rows, dimensions.columns)?;
        if weights.bytes != shape.weight_bytes
            || activation.bytes != shape.activation_bytes
            || output.bytes != shape.output_bytes
        {
            return Err(Error::InvalidQ6KProjectionShape);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let activation = activation.handle.ok_or(Error::ContextPoisoned)?;
        let output = output.handle.ok_or(Error::ContextPoisoned)?;
        if output == weight || output == activation {
            return Err(Error::OutputAliasesInput);
        }
        weight
            .validate_extent(shape.weight_bytes)
            .map_err(|_| Error::InvalidQ6KProjectionShape)?;
        activation
            .validate_extent(shape.activation_bytes)
            .map_err(|_| Error::InvalidQ6KProjectionShape)?;
        output
            .validate_extent(shape.output_bytes)
            .map_err(|_| Error::InvalidQ6KProjectionShape)?;
        let temporary_bytes = shape
            .scratch_bytes
            .checked_add(4)
            .ok_or(Error::BudgetExceeded)?;
        Ok((shape, [weight, activation, output], temporary_bytes))
    }

    pub(super) fn release_quantized_temporaries<T>(
        &self,
        operation: Result<T>,
        scratch: DeviceBuffer<'_>,
        status: DeviceBuffer<'_>,
    ) -> Result<T> {
        if self.poisoned.get() {
            // Unknown completion/restoration means these allocations and
            // their context accounting must outlive this call.
            std::mem::forget(scratch);
            std::mem::forget(status);
            return operation;
        }
        let status_free = status.release();
        if self.poisoned.get() {
            std::mem::forget(scratch);
            return combine(operation, status_free);
        }
        combine(combine(operation, status_free), scratch.release())
    }
}
