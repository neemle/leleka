//! Unqualified isolated layer bounded Q6_K column seam. No production asset admission.
use super::{
    Cell, Context, DeviceBuffer, Error, FixedOperation, Q6KShape, Rc, Result, combine, ffi, q6_k_shape, valid_size,
};
fn shape(rows: usize, columns: usize, tokens: usize) -> Result<(Q6KShape, usize, usize, usize)> {
    if !(1..=64).contains(&tokens) {
        return Err(Error::InvalidQ6KProjectionShape);
    }
    let s = q6_k_shape(rows, columns)?;
    let mul = |bytes: usize| -> Result<usize> {
        let bytes = bytes.checked_mul(tokens).ok_or(Error::InvalidQ6KProjectionShape)?;
        valid_size(bytes).map_err(|_| Error::InvalidQ6KProjectionShape)?;
        Ok(bytes)
    };
    let (x, q, y) = (mul(s.activation_bytes)?, mul(s.scratch_bytes)?, mul(s.output_bytes)?);
    Ok((s, x, q, y))
}
fn ranges(s: &Q6KShape, qbytes: usize, ybytes: usize, handles: [ffi::BufferHandle; 3]) -> Result<()> {
    let [w, q, y] = handles;
    w.validate_projection_extent(s.weight_bytes, 2)?;
    q.validate_projection_extent(qbytes, 4)?;
    y.validate_projection_extent(ybytes, 4)?;
    if y.overlaps(ybytes, w, s.weight_bytes) || y.overlaps(ybytes, q, qbytes) {
        return Err(Error::OutputAliasesInput);
    }
    if w.overlaps(s.weight_bytes, q, qbytes) {
        return Err(Error::InvalidQ6KProjectionShape);
    }
    Ok(())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
mod installed {
    use super::*;
    pub struct Prepared<'ctx> {
        scratch: DeviceBuffer<'ctx>,
        rows: usize,
        columns: usize,
        tokens: usize,
    }
    pub struct Batch<'ctx> {
        context: &'ctx Context<'ctx>,
        module: Option<ffi::ModuleHandle>,
        kernels: [ffi::FunctionHandle; 2],
        quant_attempts: Cell<usize>,
        project_attempts: Cell<usize>,
    }
    /// The two kernels of the module; a failed lookup unloads the module (poisoning the context when that fails too).
    fn resolve_kernels(context: &Context<'_>, module: ffi::ModuleHandle) -> Result<[ffi::FunctionHandle; 2]> {
        let resolved = (|| {
            Ok([
                context.driver.api.fixed_function(module, FixedOperation::Q6KQuantize)?,
                context.driver.api.fixed_function(module, FixedOperation::Q6KProject)?,
            ])
        })();
        match resolved {
            Ok(v) => Ok(v),
            Err(e) => {
                let cleanup = context.driver.api.unload(module);
                if cleanup.is_err() {
                    context.poisoned.set(true);
                    std::mem::forget(Rc::clone(&context.driver.api));
                }
                combine(Err(e), cleanup)
            }
        }
    }
    /// The quantized scratch and its one-word status; a failed second allocation releases (or, poisoned, forgets) the
    /// first.
    fn allocate_scratch_and_status<'c>(
        context: &'c Context<'c>,
        qbytes: usize,
    ) -> Result<(DeviceBuffer<'c>, DeviceBuffer<'c>)> {
        let scratch = context.allocate(qbytes)?;
        let status = match context.allocate(4) {
            Ok(v) => v,
            Err(e) => {
                if context.poisoned.get() {
                    std::mem::forget(scratch);
                    return Err(e);
                }
                return combine(Err(e), scratch.release());
            }
        };
        Ok((scratch, status))
    }
    /// Releases the temporaries after the quantize `operation`; a poisoned context forgets them instead.
    fn settle_quantize<'c>(
        context: &Context<'_>,
        operation: Result<()>,
        scratch: DeviceBuffer<'c>,
        status: DeviceBuffer<'c>,
    ) -> Result<DeviceBuffer<'c>> {
        if context.poisoned.get() {
            std::mem::forget(scratch);
            std::mem::forget(status);
            return operation.map(|()| unreachable!());
        }
        if let Err(e) = operation {
            return context.release_quantized_temporaries(Err(e), scratch, status);
        }
        if let Err(e) = status.release() {
            if context.poisoned.get() {
                std::mem::forget(scratch);
                return Err(e);
            }
            return combine(Err(e), scratch.release());
        }
        Ok(scratch)
    }
    impl Prepared<'_> {
        pub fn close(self) -> Result<()> {
            self.scratch.release()
        }
    }
    impl<'ctx> Batch<'ctx> {
        pub fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
            if context.poisoned.get() {
                return Err(Error::ContextPoisoned);
            }
            let guard = context.enter()?;
            let module = match context.driver.api.load_q6_batch_preview() {
                Ok(v) => v,
                Err(e) => return combine(Err(e), guard.finish()),
            };
            let kernels = match resolve_kernels(context, module) {
                Ok(v) => v,
                Err(e) => return combine(Err(e), guard.finish()),
            };
            if let Err(e) = guard.finish() {
                context.poisoned.set(true);
                std::mem::forget(Rc::clone(&context.driver.api));
                return Err(e);
            }
            Ok(Self {
                context,
                module: Some(module),
                kernels,
                quant_attempts: Cell::new(0),
                project_attempts: Cell::new(0),
            })
        }
        fn live(&self) -> Result<()> {
            if self.module.is_none() || self.context.poisoned.get() {
                return Err(Error::ContextPoisoned);
            }
            Ok(())
        }
        pub fn prepare(
            &self,
            x: &DeviceBuffer<'_>,
            rows: usize,
            columns: usize,
            tokens: usize,
        ) -> Result<Prepared<'ctx>> {
            self.live()?;
            let (s, xbytes, qbytes, _) = shape(rows, columns, tokens)?;
            let context = self.context;
            let xhandle = self.admit_activation(x, xbytes, qbytes)?;
            let (scratch, mut status) = allocate_scratch_and_status(context, qbytes)?;
            let operation = self.quantize_into(&s, tokens, xhandle, (&scratch, &mut status));
            let scratch = settle_quantize(context, operation, scratch, status)?;
            Ok(Prepared { scratch, rows, columns, tokens })
        }
        /// The activation is this context's exact `xbytes` and the scratch plus status fit the budget.
        fn admit_activation(&self, x: &DeviceBuffer<'_>, xbytes: usize, qbytes: usize) -> Result<ffi::BufferHandle> {
            let context = self.context;
            if !std::ptr::eq(context, x.context) {
                return Err(Error::ContextMismatch);
            }
            if x.bytes != xbytes {
                return Err(Error::InvalidQ6KProjectionShape);
            }
            let xhandle = x.handle.ok_or(Error::ContextPoisoned)?;
            xhandle.validate_projection_extent(xbytes, 4)?;
            let needed = qbytes
                .checked_add(4)
                .and_then(|b| context.allocated_bytes().checked_add(b))
                .ok_or(Error::BudgetExceeded)?;
            if needed > context.budget_bytes() {
                return Err(Error::BudgetExceeded);
            }
            Ok(xhandle)
        }
        /// Zeroes the status, quantizes the activation into the scratch and reads the status back.
        fn quantize_into(
            &self,
            s: &Q6KShape,
            tokens: usize,
            xhandle: ffi::BufferHandle,
            (scratch, status): (&DeviceBuffer<'ctx>, &mut DeviceBuffer<'ctx>),
        ) -> Result<()> {
            let context = self.context;
            status.copy_from(&[0; 4])?;
            let scratch_handle = scratch.handle.ok_or(Error::ContextPoisoned)?;
            let mut args = ffi::Q8QuantizeArguments::new(
                xhandle,
                scratch_handle,
                status.handle.ok_or(Error::ContextPoisoned)?,
                s.columns,
            );
            let guard = context.enter()?;
            let launched =
                context.driver.api.quantize_q6_batch(self.kernels[0], s.quant_grid, tokens as u32, &mut args);
            self.quant_attempts.set(self.quant_attempts.get() + 1);
            context.complete_launch(launched, args, guard)?;
            let mut bytes = [0; 4];
            status.copy_to(&mut bytes)?;
            if u32::from_le_bytes(bytes) != 0 {
                return Err(Error::InvalidQ8Activation);
            }
            Ok(())
        }
        pub fn project(&self, w: &DeviceBuffer<'_>, q: &Prepared<'_>, y: &mut DeviceBuffer<'_>) -> Result<()> {
            self.live()?;
            let context = self.context;
            let (s, qbytes, ybytes) = self.admit_projection(w, q, y)?;
            let wh = w.handle.ok_or(Error::ContextPoisoned)?;
            let qh = q.scratch.handle.ok_or(Error::ContextPoisoned)?;
            let yh = y.handle.ok_or(Error::ContextPoisoned)?;
            ranges(&s, qbytes, ybytes, [wh, qh, yh])?;
            let mut args = ffi::Q6ProjectionArguments::new(wh, qh, yh, s.rows, s.columns);
            let guard = context.enter()?;
            let launched =
                context.driver.api.project_q6_batch(self.kernels[1], s.projection_grid, q.tokens as u32, &mut args);
            self.project_attempts.set(self.project_attempts.get() + 1);
            context.complete_launch(launched, args, guard)
        }
        /// The weight, activation and output belong to this context and have the exact sizes of the shape.
        fn admit_projection(
            &self,
            w: &DeviceBuffer<'_>,
            q: &Prepared<'_>,
            y: &DeviceBuffer<'_>,
        ) -> Result<(Q6KShape, usize, usize)> {
            let context = self.context;
            if !std::ptr::eq(context, w.context)
                || !std::ptr::eq(context, q.scratch.context)
                || !std::ptr::eq(context, y.context)
            {
                return Err(Error::ContextMismatch);
            }
            let (s, _, qbytes, ybytes) = shape(q.rows, q.columns, q.tokens)?;
            if w.bytes != s.weight_bytes || q.scratch.bytes != qbytes || y.bytes != ybytes {
                return Err(Error::InvalidQ6KProjectionShape);
            }
            Ok((s, qbytes, ybytes))
        }
        pub fn close(mut self) -> Result<()> {
            self.unload()
        }
        fn unload(&mut self) -> Result<()> {
            let Some(module) = self.module.take() else {
                return Ok(());
            };
            if self.context.poisoned.get() {
                std::mem::forget(Rc::clone(&self.context.driver.api));
                return Err(Error::ContextPoisoned);
            }
            let guard = match self.context.enter() {
                Ok(v) => v,
                Err(e) => {
                    self.context.poisoned.set(true);
                    std::mem::forget(Rc::clone(&self.context.driver.api));
                    return Err(e);
                }
            };
            let cleanup = self.context.driver.api.unload(module);
            if cleanup.is_err() {
                self.context.poisoned.set(true);
                std::mem::forget(Rc::clone(&self.context.driver.api));
            }
            combine(cleanup, guard.finish())
        }
    }
    impl Drop for Batch<'_> {
        fn drop(&mut self) {
            let _ = self.unload();
        }
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use installed::{Batch, Prepared};
