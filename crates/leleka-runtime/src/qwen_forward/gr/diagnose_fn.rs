//! Moved out of the parent module by STRA-338: fn diagnose, fn diagnose_extrema, impl GrScratch, impl Drop_for_GrScratch, impl GrRead.

#[allow(unused_imports)]
use super::*;


pub(super) fn diagnose<T>(phase: GrPhase, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| {
        use std::io::Write;
        // Preserve the real error even when stderr is unavailable.
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-gr phase={phase:?} error={error:?}"
        );
    })
}

/// Only the three fixed failure sites below use existing finite readbacks.
/// This emits two aggregate extrema, never elements or extra CUDA readbacks.
pub(super) fn diagnose_extrema<T>(phase: GrPhase, result: Result<T>, finite_input: &[f32]) -> Result<T> {
    result.inspect_err(|error| {
        use std::io::Write;
        let min = finite_input.iter().copied().fold(f32::INFINITY, f32::min);
        let max = finite_input
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-gr phase={phase:?} error={error:?} input_min={min} input_max={max}"
        );
    })
}
impl<'ctx> GrScratch<'ctx> {
    pub(in super::super) fn new(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        Self::new_identity(binding.identity(), context, failed)
    }
    pub(super) fn new_identity(
        binding: BindingIdentity,
        context: &'ctx Context<'ctx>,
        failed: Rc<Cell<bool>>,
    ) -> Result<Self> {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        admit_budget(context, GR_OWNED_DEVICE_BYTES + 128 * 1024 * 1024)?;
        let mut owned: [Option<DeviceBuffer<'ctx>>; 11] = std::array::from_fn(|_| None);
        for (slot, bytes) in std::iter::once(40960)
            .chain(GR_OUTPUT_BYTES)
            .chain(GR_INJECT_BYTES)
            .enumerate()
        {
            match context.allocate(bytes).map_err(driver_error) {
                Ok(buffer) => owned[slot] = Some(buffer),
                Err(primary) => {
                    let cleanup = {
                        owned.reverse();
                        release_all(owned)
                    };
                    if primary == Error::CudaExecution || cleanup.is_err() {
                        failed.set(true);
                    }
                    return Err(primary);
                }
            }
        }
        let [
            residual,
            xn,
            down,
            activated,
            gates,
            products,
            mixed,
            read_inject,
            block,
            inject,
            candidate,
        ] = owned;
        Ok(Self {
            binding,
            context,
            residual,
            outputs: Some(RefCell::new([
                xn.ok_or(Error::CudaExecution)?,
                down.ok_or(Error::CudaExecution)?,
                activated.ok_or(Error::CudaExecution)?,
                gates.ok_or(Error::CudaExecution)?,
                products.ok_or(Error::CudaExecution)?,
                mixed.ok_or(Error::CudaExecution)?,
            ])),
            read_inject: Some(RefCell::new(read_inject.ok_or(Error::CudaExecution)?)),
            injection: Some(RefCell::new([
                block.ok_or(Error::CudaExecution)?,
                inject.ok_or(Error::CudaExecution)?,
                candidate.ok_or(Error::CudaExecution)?,
            ])),
            failed,
        })
    }
    pub(super) fn buffer(&self, context: &Context<'_>) -> Result<&DeviceBuffer<'ctx>> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if self.failed.get() || context.is_poisoned() {
            self.failed.set(true);
            return Err(Error::CudaExecution);
        }
        let buffer = self.residual.as_ref().ok_or(Error::CudaExecution)?;
        if buffer.len() != 40960 {
            return Err(Error::InvalidDimension);
        }
        Ok(buffer)
    }
    pub(super) fn validate_outputs(&self) -> Result<()> {
        let outputs = self
            .outputs
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        for (buffer, bytes) in outputs.iter().zip(GR_OUTPUT_BYTES) {
            if buffer.len() != bytes {
                return Err(Error::InvalidDimension);
            }
        }
        let read_inject = self
            .read_inject
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        if read_inject.len() != 16 {
            return Err(Error::InvalidDimension);
        }
        let injection = self
            .injection
            .as_ref()
            .ok_or(Error::CudaExecution)?
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        for (buffer, bytes) in injection.iter().zip([10240, 16, 40960]) {
            if buffer.len() != bytes {
                return Err(Error::InvalidDimension);
            }
        }
        Ok(())
    }
    pub(super) fn write(
        &mut self,
        binding: &BindingIdentity,
        context: &Context<'_>,
        streams: &[f32],
    ) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        self.buffer(context)?;
        self.validate_outputs()?;
        validate_streams(streams)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(40960)
            .map_err(|_| Error::InputAllocation)?;
        for value in streams {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let result = self
            .residual
            .as_mut()
            .ok_or(Error::CudaExecution)?
            .copy_from(&bytes)
            .map_err(driver_error);
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    pub(super) fn release_owned(&mut self) -> Result<()> {
        let outputs = self.outputs.take().map(|outputs| outputs.into_inner());
        let [xn, down, activated, gates, products, mixed] = outputs
            .map(|outputs| outputs.map(Some))
            .unwrap_or_else(|| std::array::from_fn(|_| None));
        let read_inject = self.read_inject.take().map(|slot| slot.into_inner());
        let [block, inject, candidate] = self
            .injection
            .take()
            .map(|slot| slot.into_inner().map(Some))
            .unwrap_or_else(|| std::array::from_fn(|_| None));
        let result = release_all([
            candidate,
            inject,
            block,
            read_inject,
            mixed,
            products,
            gates,
            activated,
            down,
            xn,
            self.residual.take(),
        ]);
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        let prior = if self.failed.get() {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        };
        let cleanup = self.release_owned();
        prior?;
        cleanup
    }
}

impl Drop for GrScratch<'_> {
    fn drop(&mut self) {
        let _ = self.release_owned();
    }
}
impl GrRead<'_, '_> {
    pub(in super::super) fn ready(&self) -> &ResidualReady {
        &self.ready
    }
    pub(in super::super) fn finish(self, result: Result<InjectedResidual>) -> Result<InjectedResidual> {
        if result.is_ok() && !self.injected {
            return Err(Error::IdentityMismatch);
        }
        if let Some(scratch) = &self.scratch
            && result
                .as_ref()
                .is_err_and(|error| *error == Error::CudaExecution)
        {
            scratch.failed.set(true);
        }
        // Ending the exclusive lease releases no allocation. The eager slot
        // remains charged until actor close, including failed/poisoned cases.
        result
    }
}
