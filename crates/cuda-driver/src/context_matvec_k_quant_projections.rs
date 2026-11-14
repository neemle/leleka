//! Context entry points for the f32 matvec and the Q5_K / Q6_K projections (MatvecDims), the shared Q8_1 activation
//! quantization with its scratch and status temporaries, and the closed-format project_q8_1 dispatch.

use super::{
    Context, DeviceBuffer, Error, FixedOperation, NativeWeights, ProjectionSpec, Q5KProjectionShape, Q5KShape,
    Q6KProjectionShape, Q6KShape, Result, combine, ffi,
};

/// The row and column counts of a matrix-vector product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatvecDims {
    pub rows: usize,
    pub columns: usize,
}

impl Context<'_> {
    /// Compute each row's dot product in ascending column order with separate
    /// binary32 multiply/add rounding. All buffers are exact whole allocations;
    /// output is usable as a computed vector only after a successful return.
    pub fn matvec_f32(
        &self,
        matrix: &DeviceBuffer<'_>,
        vector: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        dims: MatvecDims,
    ) -> Result<()> {
        let MatvecDims { rows, columns } = dims;
        let (shape, handles) = self.matvec_admission([matrix, vector, output], rows, columns)?;
        let [matrix_handle, vector_handle, output_handle] = handles;
        let mut arguments =
            ffi::MatvecArguments::new(matrix_handle, vector_handle, output_handle, shape.rows, shape.columns);
        let guard = self.enter()?;
        let kernel = match self.fixed_kernel(FixedOperation::Matvec) {
            Ok(kernel) => kernel,
            Err(error) => return combine(Err(error), guard.finish()),
        };
        let launch = self.driver.api.launch_matvec(kernel.function, shape.grid, &mut arguments);
        self.complete_launch(launch, arguments, guard)
    }

    /// Project one resident F32 activation through row-major Q5_K weights.
    /// Activations are quantized using the native Q8_1 block/reduction contract.
    pub fn q5_k_q8_1(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        shape: Q5KProjectionShape,
    ) -> Result<()> {
        let (shape, handles, temporary_bytes) = self.q5_k_admission(weights, activation, output, shape)?;

        // Account the complete worst-case scratch/status requirement before
        // the first context push, module load, or allocation.
        let (scratch, mut status) = self.quantized_temporaries(temporary_bytes, shape.scratch_bytes)?;
        let operation = self.q5_k_operation(&shape, handles, &scratch, &mut status);
        self.release_quantized_temporaries(operation, scratch, status)
    }

    fn q5_k_operation(
        &self,
        shape: &Q5KShape,
        handles: [ffi::BufferHandle; 3],
        scratch: &DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        status.copy_from(&[0; 4])?;
        let kernels = self.kernels_under_guard(|| self.q5_kernels())?;
        self.run_q8_quantize(kernels.quantize, shape.quant_grid, (handles[1], shape.columns), (scratch, status))?;
        let mut project_arguments = ffi::Q5ProjectionArguments::new(
            handles[0],
            scratch.handle.ok_or(Error::ContextPoisoned)?,
            handles[2],
            shape.rows,
            shape.columns,
        );
        let project_guard = self.enter()?;
        let project =
            self.driver.api.launch_q5_projection(kernels.project, shape.projection_grid, &mut project_arguments);
        self.complete_launch(project, project_arguments, project_guard)
    }

    /// Project one resident F32 activation through row-major Q6_K weights.
    /// Activations use the native Q8_1 block and reduction contract.
    pub fn q6_k_q8_1(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        dimensions: Q6KProjectionShape,
    ) -> Result<()> {
        let (shape, handles, temporary_bytes) = self.q6_k_admission(weights, activation, output, dimensions)?;

        // Charge the complete scratch/status requirement before native mutation.
        let (scratch, mut status) = self.quantized_temporaries(temporary_bytes, shape.scratch_bytes)?;
        let operation = self.q6_k_operation(&shape, handles, &scratch, &mut status);
        self.release_quantized_temporaries(operation, scratch, status)
    }

    fn q6_k_operation(
        &self,
        shape: &Q6KShape,
        handles: [ffi::BufferHandle; 3],
        scratch: &DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        status.copy_from(&[0; 4])?;
        let kernels = self.kernels_under_guard(|| self.q6_kernels())?;
        self.run_q8_quantize(kernels.quantize, shape.quant_grid, (handles[1], shape.columns), (scratch, status))?;
        let mut project_arguments = ffi::Q6ProjectionArguments::new(
            handles[0],
            scratch.handle.ok_or(Error::ContextPoisoned)?,
            handles[2],
            shape.rows,
            shape.columns,
        );
        let project_guard = self.enter()?;
        let project =
            self.driver.api.launch_q6_projection(kernels.project, shape.projection_grid, &mut project_arguments);
        self.complete_launch(project, project_arguments, project_guard)
    }

    /// Charge the complete scratch/status requirement, then allocate both. A failed status
    /// allocation gives the scratch back (or retains it when the context is poisoned).
    pub(super) fn quantized_temporaries(
        &self,
        temporary_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<(DeviceBuffer<'_>, DeviceBuffer<'_>)> {
        self.check_temporary_budget(temporary_bytes)?;
        let scratch = self.allocate(scratch_bytes)?;
        let status = match self.allocate(4) {
            Ok(status) => status,
            Err(error) => {
                if self.poisoned.get() {
                    std::mem::forget(scratch);
                    return Err(error);
                }
                return combine(Err(error), scratch.release());
            }
        };
        Ok((scratch, status))
    }

    /// Quantize the F32 activation `source` into `scratch` with the native Q8_1 kernel and require status 0.
    pub(super) fn run_q8_quantize(
        &self,
        quantize: ffi::FunctionHandle,
        grid: u32,
        (source, columns): (ffi::BufferHandle, u32),
        (scratch, status): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    ) -> Result<()> {
        let mut quant_arguments = ffi::Q8QuantizeArguments::new(
            source,
            scratch.handle.ok_or(Error::ContextPoisoned)?,
            status.handle.ok_or(Error::ContextPoisoned)?,
            columns,
        );
        let quant_guard = self.enter()?;
        let quantize = self.driver.api.launch_q8_quantize(quantize, grid, &mut quant_arguments);
        self.complete_launch(quantize, quant_arguments, quant_guard)?;

        let mut native_status = [0u8; 4];
        status.copy_to(&mut native_status)?;
        if u32::from_le_bytes(native_status) != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }

    /// Project one resident activation using a closed packed format/role.
    /// Unintegrated formats refuse before any native mutation. Output is usable
    /// only after successful synchronized return, never after a partial failure.
    pub fn project_q8_1(
        &self,
        weights: &DeviceBuffer<'_>,
        activation: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        spec: ProjectionSpec,
    ) -> Result<()> {
        self.project_q8_1_weight(NativeWeights::Raw(weights), activation, output, spec)
    }
}
