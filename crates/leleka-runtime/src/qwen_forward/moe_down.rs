//! Step-local actual Down outputs; no host/device pair constructor.
use super::{Error, K, N, Result, download_f32, driver_error, validate_values};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DownSelection {
    Routed(usize),
    Shared,
}
pub(super) struct DownScope<'ctx> {
    context: &'ctx Context<'ctx>,
    epoch: Rc<()>,
    failed: Rc<Cell<bool>>,
}
impl<'ctx> DownScope<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Self {
        Self {
            context,
            epoch: Rc::new(()),
            failed,
        }
    }
    fn check(&self) -> Result<()> {
        if self.failed.get() {
            Err(Error::CudaExecution)
        } else {
            Ok(())
        }
    }
    pub(super) fn record<T>(&self, result: &Result<T>) {
        if matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
    }
    pub(super) fn allocate(&self, bytes: usize) -> Result<TransportBuffer<'ctx>> {
        self.check()?;
        let result = self.context.allocate(bytes).map_err(driver_error);
        self.record(&result);
        Ok(TransportBuffer {
            buffer: Some(result?),
            failed: Rc::clone(&self.failed),
        })
    }
    pub(super) fn upload(&self, values: &[f32]) -> Result<TransportBuffer<'ctx>> {
        validate_values(values, values.len())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut output = self.allocate(bytes.len())?;
        let result = output.buffer_mut()?.copy_from(&bytes).map_err(driver_error);
        self.record(&result);
        if let Err(primary) = result {
            let _ = output.close();
            return Err(primary);
        }
        Ok(output)
    }
    /// The producer writes the allocation we create; only its own readback
    /// admits the next consumer. The callback is private to this stage.
    pub(super) fn project(
        &self,
        selection: DownSelection,
        project: impl FnOnce(&mut DeviceBuffer<'ctx>) -> Result<()>,
    ) -> Result<RetainedDown<'ctx>> {
        self.check()?;
        if matches!(selection, DownSelection::Routed(slot) if slot >= K) {
            return Err(Error::InvalidExpert);
        }
        let mut output = self.allocate(N * 4)?;
        let result = project(output.buffer_mut()?).and_then(|()| download_f32(output.buffer()?, N));
        self.record(&result);
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                let _ = output.close();
                return Err(primary);
            }
        };
        Ok(RetainedDown {
            output,
            values,
            epoch: Rc::clone(&self.epoch),
            context: self.context,
            selection,
        })
    }
    pub(super) fn shared_scalar(
        &self,
        activation: &DeviceBuffer<'_>,
        weights: &DeviceBuffer<'_>,
    ) -> Result<RetainedScalar<'ctx>> {
        let mut output = self.allocate(4)?;
        let result = self
            .context
            .moe_shared_scalar_f32_bf16(activation, weights, output.buffer_mut()?)
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, 1));
        self.record(&result);
        let values = match result {
            Ok(values) => values,
            Err(primary) => {
                let _ = output.close();
                return Err(primary);
            }
        };
        if !(0.0..=1.0).contains(&values[0]) {
            let _ = output.close();
            return Err(Error::NonFinite);
        }
        Ok(RetainedScalar {
            output,
            epoch: Rc::clone(&self.epoch),
            context: self.context,
        })
    }
}
pub(super) struct RetainedScalar<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
}
impl RetainedScalar<'_> {
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
pub(super) struct TransportBuffer<'ctx> {
    buffer: Option<DeviceBuffer<'ctx>>,
    failed: Rc<Cell<bool>>,
}
impl<'ctx> TransportBuffer<'ctx> {
    pub(super) fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffer.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn buffer_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffer.as_mut().ok_or(Error::IdentityMismatch)
    }
    pub(super) fn close(mut self) -> Result<()> {
        let primary = self.failed.get().then_some(Error::CudaExecution);
        let release = self.release();
        primary.map_or(release, Err)
    }
    fn release(&mut self) -> Result<()> {
        let result = self
            .buffer
            .take()
            .map_or(Ok(()), |buffer| buffer.release().map_err(driver_error));
        if result.is_err() {
            self.failed.set(true);
        }
        result
    }
}
impl Drop for TransportBuffer<'_> {
    fn drop(&mut self) {
        let _ = self.release();
    }
}
pub(super) struct RetainedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    values: Box<[f32]>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    selection: DownSelection,
}
impl<'ctx> RetainedDown<'ctx> {
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
    fn validate(&self, scope: &DownScope<'_>, selection: DownSelection) -> Result<()> {
        scope.check()?;
        if !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
            || self.selection != selection
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, N)
    }
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
    pub(super) fn scale(
        self,
        scope: &DownScope<'ctx>,
        scalar: &RetainedScalar<'_>,
    ) -> Result<ScaledDown<'ctx>> {
        self.validate(scope, DownSelection::Shared)?;
        if !Rc::ptr_eq(&scalar.epoch, &scope.epoch) || !std::ptr::eq(scalar.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_shared_scale_f32(
                self.output.buffer()?,
                scalar.output.buffer()?,
                output.buffer_mut()?,
            )
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, N));
        scope.record(&result);
        let cleanup = self.close();
        if let Err(primary) = result {
            let _ = output.close();
            return Err(primary);
        }
        if let Err(primary) = cleanup {
            let _ = output.close();
            return Err(primary);
        }
        Ok(ScaledDown {
            output,
            epoch: Rc::clone(&scope.epoch),
            context: scope.context,
        })
    }
}
pub(super) struct ScaledDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
}
impl ScaledDown<'_> {
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
pub(super) struct PackedDown<'ctx> {
    output: TransportBuffer<'ctx>,
    epoch: Rc<()>,
    context: &'ctx Context<'ctx>,
    next: usize,
}
impl<'ctx> PackedDown<'ctx> {
    pub(super) fn new(scope: &DownScope<'ctx>) -> Result<Self> {
        Ok(Self {
            output: scope.allocate(K * N * 4)?,
            epoch: Rc::clone(&scope.epoch),
            context: scope.context,
            next: 0,
        })
    }
    pub(super) fn pack(&mut self, scope: &DownScope<'_>, down: RetainedDown<'_>) -> Result<()> {
        let result = (|| {
            if !Rc::ptr_eq(&self.epoch, &scope.epoch)
                || !std::ptr::eq(self.context, scope.context)
                || self.next >= K
            {
                return Err(Error::IdentityMismatch);
            }
            down.validate(scope, DownSelection::Routed(self.next))?;
            scope
                .context
                .pack_moe_down_f32(
                    down.output.buffer()?,
                    self.output.buffer_mut()?,
                    self.next as u32,
                )
                .map_err(driver_error)
        })();
        scope.record(&result);
        let cleanup = down.close();
        result?;
        cleanup?;
        self.next += 1;
        Ok(())
    }
    pub(super) fn combine(
        &self,
        scope: &DownScope<'ctx>,
        weights: &DeviceBuffer<'_>,
        scaled: &ScaledDown<'_>,
    ) -> Result<Box<[f32]>> {
        scope.check()?;
        if self.next != K
            || !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !Rc::ptr_eq(&scaled.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
            || !std::ptr::eq(scaled.context, scope.context)
        {
            return Err(Error::IdentityMismatch);
        }
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_combine_f64(
                self.output.buffer()?,
                weights,
                scaled.output.buffer()?,
                output.buffer_mut()?,
            )
            .map_err(driver_error)
            .and_then(|()| download_f32(output.buffer()?, N));
        scope.record(&result);
        let cleanup = output.close();
        let values = result?;
        cleanup?;
        Ok(values)
    }
    pub(super) fn close(self) -> Result<()> {
        self.output.close()
    }
}

#[cfg(test)]
#[path = "moe_down_reuse_gpu.rs"]
mod moe_down_reuse_gpu;
