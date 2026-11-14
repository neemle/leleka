//! Ownership and lifetime of the retained Down device buffers: scalar, scaled shared and the packed routed Down.
//! `TransportBuffer` fails closed (a failed scope refuses every access) and releases its device memory on drop; the
//! packed owner fills K slots in order and lends only a complete, in-scope packet to the combine.

use super::{
    DeviceBuffer, DownScope, DownSelection, Error, K, N, PackedDown, Rc, Result, RetainedDown, RetainedScalar,
    ScaledDown, TransportBuffer, download_f32, driver_error, validate_values,
};

impl RetainedScalar<'_> {
    pub(in super::super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
impl<'ctx> TransportBuffer<'ctx> {
    pub(in super::super) fn buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffer.as_ref().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn buffer_mut(&mut self) -> Result<&mut DeviceBuffer<'ctx>> {
        if self.failed.get() {
            return Err(Error::CudaExecution);
        }
        self.buffer.as_mut().ok_or(Error::IdentityMismatch)
    }
    pub(in super::super) fn close(mut self) -> Result<()> {
        let primary = self.failed.get().then_some(Error::CudaExecution);
        let release = self.release();
        primary.map_or(release, Err)
    }
    pub(super) fn release(&mut self) -> Result<()> {
        let result = self.buffer.take().map_or(Ok(()), |buffer| buffer.release().map_err(driver_error));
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
impl<'ctx> RetainedDown<'ctx> {
    /// Borrow only this genuine completed row after original epoch/context,
    /// selection and full finite validation; no mutable or replacement owner.
    pub(in super::super) fn with_completed<T>(
        &self,
        scope: &DownScope<'ctx>,
        selection: DownSelection,
        consume: impl FnOnce(&DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.validate(scope, selection)?;
        let result = consume(self.output.buffer()?);
        scope.record(&result);
        result
    }

    pub(in super::super) fn values(&self) -> &[f32] {
        &self.values
    }
    pub(super) fn validate(&self, scope: &DownScope<'_>, selection: DownSelection) -> Result<()> {
        scope.check()?;
        if !Rc::ptr_eq(&self.epoch, &scope.epoch)
            || !std::ptr::eq(self.context, scope.context)
            || self.selection != selection
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, N)
    }
    pub(in super::super) fn close(self) -> Result<()> {
        self.output.close()
    }
    pub(in super::super) fn scale(
        self,
        scope: &DownScope<'ctx>,
        scalar: &RetainedScalar<'_>,
    ) -> Result<ScaledDown<'ctx>> {
        self.validate(scope, DownSelection::Shared)?;
        scalar_in_scope(scalar, scope)?;
        let mut output = scope.allocate(N * 4)?;
        let result = scope
            .context
            .moe_shared_scale_f32(self.output.buffer()?, scalar.output.buffer()?, output.buffer_mut()?)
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
        Ok(ScaledDown { output, epoch: Rc::clone(&scope.epoch), context: scope.context })
    }
}
impl ScaledDown<'_> {
    pub(in super::super) fn close(self) -> Result<()> {
        self.output.close()
    }
}
impl<'ctx> PackedDown<'ctx> {
    pub(in super::super) fn new(scope: &DownScope<'ctx>) -> Result<Self> {
        Ok(Self { output: scope.allocate(K * N * 4)?, epoch: Rc::clone(&scope.epoch), context: scope.context, next: 0 })
    }
    pub(in super::super) fn pack(&mut self, scope: &DownScope<'_>, down: RetainedDown<'_>) -> Result<()> {
        let result = (|| {
            if !Rc::ptr_eq(&self.epoch, &scope.epoch) || !std::ptr::eq(self.context, scope.context) || self.next >= K {
                return Err(Error::IdentityMismatch);
            }
            down.validate(scope, DownSelection::Routed(self.next))?;
            scope
                .context
                .pack_moe_down_f32(down.output.buffer()?, self.output.buffer_mut()?, self.next as u32)
                .map_err(driver_error)
        })();
        scope.record(&result);
        let cleanup = down.close();
        result?;
        cleanup?;
        self.next += 1;
        Ok(())
    }
    /// Only the real complete invocation packet is borrowed; no mutable view,
    /// caller-supplied coverage or replacement epoch can enter the callback.
    pub(in super::super) fn with_completed<T>(
        &self,
        scope: &DownScope<'ctx>,
        execute: impl FnOnce(&DeviceBuffer<'ctx>) -> Result<T>,
    ) -> Result<T> {
        scope.check()?;
        if self.next != K || !Rc::ptr_eq(&self.epoch, &scope.epoch) || !std::ptr::eq(self.context, scope.context) {
            return Err(Error::IdentityMismatch);
        }
        let result = execute(self.output.buffer()?);
        scope.record(&result);
        result
    }
    pub(in super::super) fn combine(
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
        combine_routed_shared(scope, &self.output, weights, scaled)
    }
    pub(in super::super) fn close(self) -> Result<()> {
        self.output.close()
    }
}

fn scalar_in_scope(scalar: &RetainedScalar<'_>, scope: &DownScope<'_>) -> Result<()> {
    if !Rc::ptr_eq(&scalar.epoch, &scope.epoch) || !std::ptr::eq(scalar.context, scope.context) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn capture_oracle_parts(routed: &TransportBuffer<'_>, scaled: &ScaledDown<'_>) -> Result<()> {
    if super::super::super::oracle_capture::enabled() {
        super::super::super::oracle_capture::stage_current("routed_parts", &download_f32(routed.buffer()?, K * N)?)?;
        super::super::super::oracle_capture::stage_current(
            "shared_scaled",
            &download_f32(scaled.output.buffer()?, N)?,
        )?;
    }
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn capture_mmq_observation(routed: &TransportBuffer<'_>, scaled: &ScaledDown<'_>) -> Result<()> {
    if crate::qwen_forward::layer0_mmq_observation::enabled() {
        crate::qwen_forward::layer0_mmq_observation::packed_shared(
            &download_f32(routed.buffer()?, K * N)?,
            &download_f32(scaled.output.buffer()?, N)?,
        )?;
    }
    Ok(())
}

/// Shared routed-plus-shared combine of the packed and resident Down owners: test captures, then one combine
/// into a fresh output whose close error only surfaces after the primary result.
pub(super) fn combine_routed_shared<'ctx>(
    scope: &DownScope<'ctx>,
    routed: &TransportBuffer<'ctx>,
    weights: &DeviceBuffer<'_>,
    scaled: &ScaledDown<'_>,
) -> Result<Box<[f32]>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    capture_oracle_parts(routed, scaled)?;
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    capture_mmq_observation(routed, scaled)?;
    let mut output = scope.allocate(N * 4)?;
    let result = scope
        .context
        .moe_combine_f64(routed.buffer()?, weights, scaled.output.buffer()?, output.buffer_mut()?)
        .map_err(driver_error)
        .and_then(|()| download_f32(output.buffer()?, N));
    scope.record(&result);
    let cleanup = output.close();
    result.and_then(|values| cleanup.map(|()| values))
}
