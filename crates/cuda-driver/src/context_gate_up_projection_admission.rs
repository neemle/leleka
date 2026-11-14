//! Admission of projection launches on a Context: owner, shape, alias and temporary-budget checks for the prepared
//! routed gate/up Q8 path, the native-weight projections and the Q5_K / Q6_K matvec before any native mutation.

use super::{
    Context, DeviceBuffer, Error, NativeWeights, ProjectionKind, ProjectionShape, ProjectionSpec, Q5KProjectionShape,
    Q5KShape, Q6KProjectionShape, Q6KShape, Result, RoutedFormat, RoutedGateUpQ8, combine, ffi, projection_ranges,
    projection_shape, q5_k_shape, q6_k_shape,
};

impl Context<'_> {
    pub(super) fn project_routed_gate_up_prepared_weight(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        prepared: &RoutedGateUpQ8<'_>,
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        let weights = weight_owner.buffer()?;
        let scratch = self.prepared_scratch(weights, prepared, output)?;
        let (kind, shape) = Self::gate_up_prepared_shape(&weight_owner, prepared, scratch, output, format)?;
        let [weight, quantized, out] =
            Self::gate_up_prepared_handles(&shape, weights, scratch, (prepared, output), kind)?;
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
        let kernel = self.kernels_under_guard(|| self.common_kernels(kind).map(|kernels| kernels.1))?;
        let mut arguments = ffi::ProjectionArguments::new(weight, quantized, out, shape.rows, shape.columns);
        let guard = self.enter()?;
        let launch = self.driver.api.launch_projection(kernel, shape.projection_grid, &mut arguments);
        self.complete_launch(launch, arguments, guard)
    }

    fn prepared_scratch<'p, 'c>(
        &self,
        weights: &DeviceBuffer<'_>,
        prepared: &'p RoutedGateUpQ8<'c>,
        output: &DeviceBuffer<'_>,
    ) -> Result<&'p DeviceBuffer<'c>> {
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
        Ok(scratch)
    }

    fn gate_up_prepared_shape(
        weight_owner: &NativeWeights<'_, '_>,
        prepared: &RoutedGateUpQ8<'_>,
        scratch: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<(ProjectionKind, ProjectionShape)> {
        if !matches!(format, RoutedFormat::IQ3_XXS | RoutedFormat::IQ3_S | RoutedFormat::IQ2_S | RoutedFormat::IQ4_XS) {
            return Err(Error::UnsupportedProjection);
        }
        let kind = ProjectionKind::Routed(format);
        if !ffi::projection_available(kind) {
            return Err(Error::UnsupportedProjection);
        }
        let shape = projection_shape(ProjectionSpec { kind, rows: 640, columns: 2560 })?;
        weight_owner.validate(ProjectionSpec { kind, rows: 640, columns: 2560 }, shape.weight_bytes)?;
        if prepared.activation.bytes != shape.activation_bytes
            || scratch.bytes != shape.scratch_bytes
            || output.bytes != shape.output_bytes
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok((kind, shape))
    }

    fn gate_up_prepared_handles(
        shape: &ProjectionShape,
        weights: &DeviceBuffer<'_>,
        scratch: &DeviceBuffer<'_>,
        (prepared, output): (&RoutedGateUpQ8<'_>, &DeviceBuffer<'_>),
        kind: ProjectionKind,
    ) -> Result<[ffi::BufferHandle; 3]> {
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let original = prepared.activation.handle.ok_or(Error::ContextPoisoned)?;
        let quantized = scratch.handle.ok_or(Error::ContextPoisoned)?;
        let out = output.handle.ok_or(Error::ContextPoisoned)?;
        projection_ranges(kind, shape, [weight, original, out])?;
        if out.overlaps(shape.output_bytes, weight, weights.bytes) {
            return Err(Error::OutputAliasesInput);
        }
        quantized.validate_projection_extent(shape.scratch_bytes, 4)?;
        if out.overlaps(shape.output_bytes, quantized, shape.scratch_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        Ok([weight, quantized, out])
    }

    pub(super) fn projection_admission_weight(
        &self,
        weight_owner: NativeWeights<'_, '_>,
        activation: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        spec: ProjectionSpec,
    ) -> Result<(ProjectionShape, [ffi::BufferHandle; 3], usize)> {
        let weights = weight_owner.buffer()?;
        self.check_projection_owners([weights, activation, output])?;
        let shape = Self::admitted_shape(&weight_owner, spec, (activation.bytes, output.bytes))?;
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
        self.check_temporary_budget(temporary_bytes)?;
        Ok((shape, handles, temporary_bytes))
    }

    fn check_projection_owners(&self, buffers: [&DeviceBuffer<'_>; 3]) -> Result<()> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        for buffer in buffers {
            if !std::ptr::eq(self, buffer.context) {
                return Err(Error::ContextMismatch);
            }
            if buffer.handle.is_none() {
                return Err(Error::ContextPoisoned);
            }
        }
        Ok(())
    }

    fn admitted_shape(
        weight_owner: &NativeWeights<'_, '_>,
        spec: ProjectionSpec,
        (activation_bytes, output_bytes): (usize, usize),
    ) -> Result<ProjectionShape> {
        if !ffi::projection_available(spec.kind) {
            return Err(Error::UnsupportedProjection);
        }
        let shape = projection_shape(spec)?;
        weight_owner.validate(spec, shape.weight_bytes)?;
        if activation_bytes != shape.activation_bytes || output_bytes != shape.output_bytes {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(shape)
    }

    /// Charge the complete scratch/status requirement before native mutation.
    pub(super) fn check_temporary_budget(&self, temporary_bytes: usize) -> Result<()> {
        let total = self.allocated.get().checked_add(temporary_bytes).ok_or(Error::BudgetExceeded)?;
        if total > self.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    pub(super) fn q5_k_admission(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        dimensions: Q5KProjectionShape,
    ) -> Result<(Q5KShape, [ffi::BufferHandle; 3], usize)> {
        self.check_k_owners([weights, activation, output])?;
        let shape = q5_k_shape(dimensions.rows, dimensions.columns)?;
        let extents = [shape.weight_bytes, shape.activation_bytes, shape.output_bytes];
        let handles = Self::k_handles([weights, activation, output], extents, Error::InvalidQ5KProjectionShape)?;
        let temporary_bytes = shape.scratch_bytes.checked_add(4).ok_or(Error::BudgetExceeded)?;
        Ok((shape, handles, temporary_bytes))
    }

    pub(super) fn q6_k_admission(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
        dimensions: Q6KProjectionShape,
    ) -> Result<(Q6KShape, [ffi::BufferHandle; 3], usize)> {
        self.check_k_owners([weights, activation, output])?;
        let shape = q6_k_shape(dimensions.rows, dimensions.columns)?;
        let extents = [shape.weight_bytes, shape.activation_bytes, shape.output_bytes];
        let handles = Self::k_handles([weights, activation, output], extents, Error::InvalidQ6KProjectionShape)?;
        let temporary_bytes = shape.scratch_bytes.checked_add(4).ok_or(Error::BudgetExceeded)?;
        Ok((shape, handles, temporary_bytes))
    }

    fn check_k_owners(&self, [weights, activation, output]: [&DeviceBuffer<'_>; 3]) -> Result<()> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, weights.context)
            || !std::ptr::eq(self, activation.context)
            || !std::ptr::eq(self, output.context)
        {
            return Err(Error::ContextMismatch);
        }
        Ok(())
    }

    /// Exact byte counts, handles, output aliasing and extents of a K-quant projection;
    /// `invalid` is the shape error of that format.
    fn k_handles(
        [weights, activation, output]: [&DeviceBuffer<'_>; 3],
        extents: [usize; 3],
        invalid: Error,
    ) -> Result<[ffi::BufferHandle; 3]> {
        if weights.bytes != extents[0] || activation.bytes != extents[1] || output.bytes != extents[2] {
            return Err(invalid);
        }
        let weight = weights.handle.ok_or(Error::ContextPoisoned)?;
        let activation = activation.handle.ok_or(Error::ContextPoisoned)?;
        let output = output.handle.ok_or(Error::ContextPoisoned)?;
        if output == weight || output == activation {
            return Err(Error::OutputAliasesInput);
        }
        let handles = [weight, activation, output];
        Self::check_k_extents(handles, extents, invalid)?;
        Ok(handles)
    }

    fn check_k_extents(handles: [ffi::BufferHandle; 3], extents: [usize; 3], invalid: Error) -> Result<()> {
        handles[0].validate_extent(extents[0]).map_err(|_| invalid.clone())?;
        handles[1].validate_extent(extents[1]).map_err(|_| invalid.clone())?;
        handles[2].validate_extent(extents[2]).map_err(|_| invalid)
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
