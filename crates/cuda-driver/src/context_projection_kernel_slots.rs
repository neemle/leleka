//! Kernel cache of Context: matvec admission, the per-operation FixedKernel slots, the Q5 / Q6 pair kernels and the
//! projection kernel pairs, each loaded lazily with the context current and unloaded on failure by poisoning.

use super::{
    Cell, Context, DeviceBuffer, Error, FixedKernel, FixedOperation, FixedPairKernels, MatvecShape, ProjectionKernels,
    ProjectionKind, Rc, Result, combine, ffi, matvec_allocations, matvec_shape,
};

impl Context<'_> {
    pub(super) fn matvec_admission(
        &self,
        buffers: [&DeviceBuffer<'_>; 3],
        rows: usize,
        columns: usize,
    ) -> Result<(MatvecShape, [ffi::BufferHandle; 3])> {
        let [matrix, vector, output] = buffers;
        if self.poisoned.get() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !self.owns_all(buffers) {
            return Err(Error::ContextMismatch);
        }
        let shape = matvec_shape(rows, columns)?;
        if matrix.bytes != shape.matrix_bytes
            || vector.bytes != shape.vector_bytes
            || output.bytes != shape.output_bytes
        {
            return Err(Error::InvalidMatvecShape);
        }
        let handles = matvec_allocations(matrix.handle, vector.handle, output.handle, &shape)?;
        Ok((shape, [handles.0, handles.1, handles.2]))
    }
    pub(super) fn kernel_slot(&self, operation: FixedOperation) -> &Cell<Option<FixedKernel>> {
        match operation {
            FixedOperation::VectorAdd => &self.vector_add_kernel,
            FixedOperation::GrReadFinite => &self.gr_read_guard_kernel,
            FixedOperation::Matvec => &self.matvec_kernel,
            FixedOperation::CommonQuantize => &self.common_quantizer,
            FixedOperation::GroupedIq3 => &self.grouped_iq3,
            FixedOperation::GroupedIq2 => &self.grouped_iq2,
            FixedOperation::GroupedIq3S => &self.grouped_iq3_s,
            FixedOperation::GroupedIq4Xs => &self.grouped_iq4_xs,
            _ => self.kernel_slot_rest(operation),
        }
    }
    fn kernel_slot_rest(&self, operation: FixedOperation) -> &Cell<Option<FixedKernel>> {
        match operation {
            FixedOperation::GroupedIq3SNc4 => &self.grouped_iq3_s_nc4,
            FixedOperation::GroupedIq4XsNc4 => &self.grouped_iq4_xs_nc4,
            FixedOperation::GroupedSwiglu => &self.grouped_swiglu,
            FixedOperation::GroupedDownIq4 => &self.grouped_down_iq4,
            FixedOperation::GroupedDownQ2 => &self.grouped_down_q2,
            FixedOperation::VectorAdd
            | FixedOperation::GrReadFinite
            | FixedOperation::Matvec
            | FixedOperation::CommonQuantize
            | FixedOperation::GroupedIq3
            | FixedOperation::GroupedIq2
            | FixedOperation::GroupedIq3S
            | FixedOperation::GroupedIq4Xs => unreachable!("kernel_slot answers this operation"),
            FixedOperation::Projection(_) => {
                unreachable!("format modules publish all required entries atomically")
            }
            FixedOperation::Q5K | FixedOperation::Q5KQuantize | FixedOperation::Q5KProject => {
                unreachable!("Q5_K kernels are cached as an atomic pair")
            }
            FixedOperation::Q6K | FixedOperation::Q6KQuantize | FixedOperation::Q6KProject => {
                unreachable!("Q6_K kernels are cached as an atomic pair")
            }
        }
    }
    pub(super) fn fixed_kernel(&self, operation: FixedOperation) -> Result<FixedKernel> {
        let slot = self.kernel_slot(operation);
        if let Some(kernel) = slot.get() {
            return Ok(kernel);
        }
        let module = self.driver.api.load_fixed_module(operation)?;
        match self.driver.api.fixed_function(module, operation) {
            Ok(function) => {
                let kernel = FixedKernel { module, function };
                slot.set(Some(kernel));
                Ok(kernel)
            }
            Err(error) => {
                // Local usable handle consumed by this single unload attempt;
                // no cache publishes a partial module or retries failed unload.
                let cleanup = self.driver.api.unload(module);
                if cleanup.is_err() {
                    self.poisoned.set(true);
                    std::mem::forget(Rc::clone(&self.driver.api));
                }
                combine(Err(error), cleanup)
            }
        }
    }
    pub(super) fn unload_kernel(&self, operation: FixedOperation) -> Result<()> {
        // Consume BEFORE attempting unload; even an error can invalidate it.
        let Some(kernel) = self.kernel_slot(operation).take() else {
            return Ok(());
        };
        if self.poisoned.get() {
            // An uncertain context may still own code from this module.
            std::mem::forget(Rc::clone(&self.driver.api));
            return Ok(());
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let unload = self.driver.api.unload(kernel.module);
        if unload.is_err() {
            self.poisoned.set(true);
        }
        combine(unload, guard.finish())
    }
    /// Unload a module whose entries could not all be resolved; a failed unload poisons the context.
    fn abandon_module<T>(&self, module: ffi::ModuleHandle, error: Error) -> Result<T> {
        let cleanup = self.driver.api.unload(module);
        if cleanup.is_err() {
            self.poisoned.set(true);
            std::mem::forget(Rc::clone(&self.driver.api));
        }
        combine(Err(error), cleanup)
    }
    pub(super) fn fixed_pair(
        &self,
        cache: &Cell<Option<FixedPairKernels>>,
        module_op: FixedOperation,
        quantize_op: FixedOperation,
        project_op: FixedOperation,
    ) -> Result<FixedPairKernels> {
        if let Some(kernels) = cache.get() {
            return Ok(kernels);
        }
        let module = self.driver.api.load_fixed_module(module_op)?;
        let quantize = match self.driver.api.fixed_function(module, quantize_op) {
            Ok(function) => function,
            Err(error) => return self.abandon_module(module, error),
        };
        let project = match self.driver.api.fixed_function(module, project_op) {
            Ok(function) => function,
            Err(error) => return self.abandon_module(module, error),
        };
        let kernels = FixedPairKernels { module, quantize, project };
        // Publish only after both closed fixed entries resolve successfully.
        cache.set(Some(kernels));
        Ok(kernels)
    }
    pub(super) fn q5_kernels(&self) -> Result<FixedPairKernels> {
        self.fixed_pair(&self.q5_k_kernel, FixedOperation::Q5K, FixedOperation::Q5KQuantize, FixedOperation::Q5KProject)
    }
    pub(super) fn q6_kernels(&self) -> Result<FixedPairKernels> {
        self.fixed_pair(&self.q6_k_kernel, FixedOperation::Q6K, FixedOperation::Q6KQuantize, FixedOperation::Q6KProject)
    }
    pub(super) fn unload_pair(&self, cache: &Cell<Option<FixedPairKernels>>) -> Result<()> {
        let Some(kernels) = cache.take() else {
            return Ok(());
        };
        if self.poisoned.get() {
            // A failed completion makes module use uncertain; retain the
            // Driver library with the intentionally abandoned module handle.
            std::mem::forget(Rc::clone(&self.driver.api));
            return Ok(());
        }
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let unload = self.driver.api.unload(kernels.module);
        if unload.is_err() {
            self.poisoned.set(true);
            std::mem::forget(Rc::clone(&self.driver.api));
        }
        combine(unload, guard.finish())
    }
    /// Resolve kernels with this context current; the context is restored on every path.
    pub(super) fn kernels_under_guard<T>(&self, resolve: impl FnOnce() -> Result<T>) -> Result<T> {
        let guard = self.enter()?;
        let kernels = match resolve() {
            Ok(kernels) => kernels,
            Err(error) => return combine(Err(error), guard.finish()),
        };
        combine(Ok(kernels), guard.finish())
    }
    pub(super) fn common_kernels(&self, kind: ProjectionKind) -> Result<(ffi::FunctionHandle, ffi::FunctionHandle)> {
        let quantizer = self.fixed_kernel(FixedOperation::CommonQuantize)?;
        let slot = &self.projection_kernels[kind.layout().0];
        let kernels = if let Some(kernels) = slot.get() {
            kernels
        } else {
            let kernels = self.load_projection_kernels(kind)?;
            slot.set(Some(kernels));
            kernels
        };
        let project = match kind {
            ProjectionKind::Dense(_) => kernels.dense,
            ProjectionKind::Routed(_) => kernels.routed,
        }
        .ok_or(Error::InvalidDriverValue("fixed projection cache"))?;
        Ok((quantizer.function, project))
    }
    fn load_projection_kernels(&self, kind: ProjectionKind) -> Result<ProjectionKernels> {
        let module = self.driver.api.load_fixed_module(FixedOperation::Projection(kind))?;
        match self.resolve_projection_functions(module, kind) {
            Ok(kernels) => Ok(kernels),
            Err(error) => self.abandon_module(module, error),
        }
    }
    fn resolve_projection_functions(
        &self,
        module: ffi::ModuleHandle,
        kind: ProjectionKind,
    ) -> Result<ProjectionKernels> {
        let (dense, routed) = kind.required_modes();
        let dense = dense.map(|k| self.driver.api.fixed_function(module, FixedOperation::Projection(k))).transpose()?;
        let routed =
            routed.map(|k| self.driver.api.fixed_function(module, FixedOperation::Projection(k))).transpose()?;
        Ok(ProjectionKernels { module, dense, routed })
    }
}
