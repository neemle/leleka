//! Moved out of the parent module by STRA-338: impl Context (3).

#[allow(unused_imports)]
use super::*;

impl Context<'_> {
    pub(super) fn project_q8_1_weight(
        &self,
        weights: NativeWeights<'_, '_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        spec: ProjectionSpec,
    ) -> Result<()> {
        let (shape, handles, temporary_bytes) =
            self.projection_admission_weight(weights, activation, output, spec)?;

        // Charge the complete scratch/status requirement before native mutation.
        let total = self
            .allocated
            .get()
            .checked_add(temporary_bytes)
            .ok_or(Error::BudgetExceeded)?;
        if total > self.budget {
            return Err(Error::BudgetExceeded);
        }

        let scratch = self.allocate(shape.scratch_bytes)?;
        let mut status = match self.allocate(4) {
            Ok(status) => status,
            Err(error) => {
                if self.poisoned.get() {
                    std::mem::forget(scratch);
                    return Err(error);
                }
                return combine(Err(error), scratch.release());
            }
        };

        let operation = (|| {
            status.copy_from(&[0; 4])?;
            let kernels = {
                let guard = self.enter()?;
                let kernels = match self.common_kernels(spec.kind) {
                    Ok(kernels) => kernels,
                    Err(error) => return combine(Err(error), guard.finish()),
                };
                combine(Ok(kernels), guard.finish())?
            };

            let mut quant_arguments = ffi::Q8QuantizeArguments::new(
                handles[1],
                scratch.handle.ok_or(Error::ContextPoisoned)?,
                status.handle.ok_or(Error::ContextPoisoned)?,
                shape.columns,
            );
            let quant_guard = self.enter()?;
            let quantize = self.driver.api.launch_q8_quantize(
                kernels.0,
                shape.quant_grid,
                &mut quant_arguments,
            );
            self.complete_launch(quantize, quant_arguments, quant_guard)?;

            let mut native_status = [0u8; 4];
            status.copy_to(&mut native_status)?;
            if u32::from_le_bytes(native_status) != 0 {
                return Err(Error::InvalidQ8Activation);
            }

            let mut project_arguments = ffi::ProjectionArguments::new(
                handles[0],
                scratch.handle.ok_or(Error::ContextPoisoned)?,
                handles[2],
                shape.rows,
                shape.columns,
            );
            let project_guard = self.enter()?;
            let project = self.driver.api.launch_projection(
                kernels.1,
                shape.projection_grid,
                &mut project_arguments,
            );
            self.complete_launch(project, project_arguments, project_guard)
        })();

        self.release_quantized_temporaries(operation, scratch, status)
    }

    /// Prepare exactly 2560 F32 values with the existing native quantizer.
    /// Success attests synchronized completion, restored context and status0.
    pub fn prepare_routed_gate_up_q8<'context>(
        &'context self,
        activation: &'context DeviceBuffer<'context>,
    ) -> Result<RoutedGateUpQ8<'context>> {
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
        let total = self
            .allocated
            .get()
            .checked_add(2884)
            .ok_or(Error::BudgetExceeded)?;
        if total > self.budget {
            return Err(Error::BudgetExceeded);
        }
        let scratch = self.allocate(2880)?;
        let mut status = match self.allocate(4) {
            Ok(status) => status,
            Err(error) => {
                if self.poisoned.get() {
                    std::mem::forget(scratch);
                    return Err(error);
                }
                return combine(Err(error), scratch.release());
            }
        };
        let operation = (|| {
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
            let kernel = {
                let guard = self.enter()?;
                let kernel = match self.fixed_kernel(FixedOperation::CommonQuantize) {
                    Ok(kernel) => kernel,
                    Err(error) => return combine(Err(error), guard.finish()),
                };
                combine(Ok(kernel), guard.finish())?
            };
            let mut arguments =
                ffi::Q8QuantizeArguments::new(source, quantized, status_handle, 2560);
            let guard = self.enter()?;
            let launch = self
                .driver
                .api
                .launch_q8_quantize(kernel.function, 10, &mut arguments);
            self.complete_launch(launch, arguments, guard)?;
            let mut native_status = [0u8; 4];
            status.copy_to(&mut native_status)?;
            if u32::from_le_bytes(native_status) != 0 {
                return Err(Error::InvalidQ8Activation);
            }
            Ok(())
        })();
        if let Err(error) = operation {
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
        Ok(RoutedGateUpQ8 {
            activation,
            scratch: Some(scratch),
        })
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
        self.project_routed_gate_up_prepared_weight(
            NativeWeights::Raw(weights),
            prepared,
            output,
            format,
        )
    }
}
