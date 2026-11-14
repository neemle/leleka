//! Q8_1 weight projection of one activation and the routed gate/up path: quantizing the activation once into a
//! RoutedGateUpQ8 (prepare), then projecting prepared scratch with each expert weight.

use super::{
    Context, DeviceBuffer, Error, FixedOperation, NativeWeights, ProjectionShape, ProjectionSpec, Result, RoutedFormat,
    RoutedGateUpQ8, combine, ffi,
};

impl Context<'_> {
    pub(super) fn project_q8_1_weight(
        &self,
        weights: NativeWeights<'_, '_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        spec: ProjectionSpec,
    ) -> Result<()> {
        let (shape, handles, temporary_bytes) = self.projection_admission_weight(weights, activation, output, spec)?;

        // Charge the complete scratch/status requirement before native mutation.
        let (scratch, mut status) = self.quantized_temporaries(temporary_bytes, shape.scratch_bytes)?;
        let operation = self.project_q8_1_operation(spec, &shape, handles, (&scratch, &mut status));
        self.release_quantized_temporaries(operation, scratch, status)
    }

    fn project_q8_1_operation(
        &self,
        spec: ProjectionSpec,
        shape: &ProjectionShape,
        handles: [ffi::BufferHandle; 3],
        (scratch, status): (&DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    ) -> Result<()> {
        status.copy_from(&[0; 4])?;
        let kernels = self.kernels_under_guard(|| self.common_kernels(spec.kind))?;
        self.run_q8_quantize(kernels.0, shape.quant_grid, (handles[1], shape.columns), (scratch, status))?;
        let mut project_arguments = ffi::ProjectionArguments::new(
            handles[0],
            scratch.handle.ok_or(Error::ContextPoisoned)?,
            handles[2],
            shape.rows,
            shape.columns,
        );
        let project_guard = self.enter()?;
        let project = self.driver.api.launch_projection(kernels.1, shape.projection_grid, &mut project_arguments);
        self.complete_launch(project, project_arguments, project_guard)
    }

    /// Prepare exactly 2560 F32 values with the existing native quantizer.
    /// Success attests synchronized completion, restored context and status0.
    pub fn prepare_routed_gate_up_q8<'context>(
        &'context self,
        activation: &'context DeviceBuffer<'context>,
    ) -> Result<RoutedGateUpQ8<'context>> {
        let source = self.gate_up_source(activation)?;
        let (scratch, mut status) = self.quantized_temporaries(2884, 2880)?;
        if let Err(error) = self.prepare_gate_up_operation(source, (&scratch, &mut status)) {
            return self.release_quantized_temporaries(Err(error), scratch, status);
        }
        // The status owner must be reclaimed successfully before publishing
        // the ready activation. Cleanup failure cannot mint a success owner.
        if let Err(error) = status.release() {
            if self.poisoned.get() {
                std::mem::forget(scratch);
                return Err(error);
            }
            return combine(Err(error), scratch.release());
        }
        Ok(RoutedGateUpQ8 { activation, scratch: Some(scratch) })
    }

    fn gate_up_source(&self, activation: &DeviceBuffer<'_>) -> Result<ffi::BufferHandle> {
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, activation.context) {
            return Err(Error::ContextMismatch);
        }
        let source = activation.handle.ok_or(Error::ContextPoisoned)?;
        if activation.bytes != 10240 {
            return Err(Error::InvalidProjectionShape);
        }
        source.validate_projection_extent(10240, 4)?;
        Ok(source)
    }

    fn prepare_gate_up_operation(
        &self,
        source: ffi::BufferHandle,
        (scratch, status): (&DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    ) -> Result<()> {
        let quantized = scratch.handle.ok_or(Error::ContextPoisoned)?;
        let status_handle = status.handle.ok_or(Error::ContextPoisoned)?;
        quantized.validate_projection_extent(2880, 4)?;
        status_handle.validate_projection_extent(4, 4)?;
        if quantized.overlaps(2880, source, 10240)
            || status_handle.overlaps(4, source, 10240)
            || status_handle.overlaps(4, quantized, 2880)
        {
            return Err(Error::OutputAliasesInput);
        }
        status.copy_from(&[0; 4])?;
        let kernel = self.kernels_under_guard(|| self.fixed_kernel(FixedOperation::CommonQuantize))?;
        self.run_q8_quantize(kernel.function, 10, (source, 2560), (scratch, status))
    }

    /// Project a fixed routed 640x2560 Gate/Up matrix using prepared Q8_1.
    /// No activation quantization or temporary device allocation is repeated.
    pub fn project_routed_gate_up_prepared(
        &self,
        weights: &DeviceBuffer<'_>,
        prepared: &RoutedGateUpQ8<'_>,
        output: &mut DeviceBuffer<'_>,
        format: RoutedFormat,
    ) -> Result<()> {
        self.project_routed_gate_up_prepared_weight(NativeWeights::Raw(weights), prepared, output, format)
    }
}
