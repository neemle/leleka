//! First real chunk primitive: one launch over independent GR token columns.
//! Numerical experiment only; no production asset admission or session commit.
use super::{Context, DeviceBuffer, Error, Operation, Result, qwen_ffi};
// used only with some cargo features or targets of this crate
#[allow(unused_imports)]
use super::{Arguments, Backend, combine, ffi, ranges_layout};
/// The four device buffers of one batched residual-inject launch.
pub struct GrInjectBuffers<'a, 'b> {
    pub residual: &'a DeviceBuffer<'b>,
    pub output: &'a DeviceBuffer<'b>,
    pub inject: &'a DeviceBuffer<'b>,
    pub candidate: &'a mut DeviceBuffer<'b>,
}
/// The device buffers of one batched norm launch (shared gamma, per-token residual and output).
pub struct GrNormBuffers<'a, 'b> {
    pub residual: &'a DeviceBuffer<'b>,
    pub gamma: &'a DeviceBuffer<'b>,
    pub output: &'a mut DeviceBuffer<'b>,
}
fn batch_layout(operation: Operation, tokens: usize) -> Result<qwen_ffi::Layout> {
    if !(1..=64).contains(&tokens)
        || !matches!(
            operation,
            Operation::Norm | Operation::LayerGate | Operation::FinalGate | Operation::InjectResidual
        )
    {
        return Err(Error::InvalidQwenShape);
    }
    let mut layout = operation.layout();
    for i in 0..layout.count {
        if operation == Operation::Norm && i == 1 {
            continue;
        }
        layout.bytes[i] = layout.bytes[i].checked_mul(tokens).ok_or(Error::InvalidQwenShape)?;
    }
    if operation != Operation::Norm {
        layout.columns = layout.columns.checked_mul(tokens as u32).ok_or(Error::InvalidQwenShape)?;
    }
    layout.grid_y = tokens as u32;
    Ok(layout)
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
mod installed {
    use super::*;
    fn slot(operation: Operation) -> Result<usize> {
        match operation {
            Operation::LayerGate => Ok(0),
            Operation::FinalGate => Ok(1),
            Operation::InjectResidual => Ok(2),
            Operation::Norm => Ok(3),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    fn gr_functions(context: &Context<'_>, module: ffi::ModuleHandle) -> Result<[ffi::FunctionHandle; 4]> {
        Ok([
            context.driver.api.qwen_function(module, Operation::LayerGate)?,
            context.driver.api.qwen_function(module, Operation::FinalGate)?,
            context.driver.api.qwen_function(module, Operation::InjectResidual)?,
            context.driver.api.qwen_function(module, Operation::Norm)?,
        ])
    }
    pub struct GrBatchPreview<'ctx> {
        context: &'ctx Context<'ctx>,
        module: Option<ffi::ModuleHandle>,
        functions: [ffi::FunctionHandle; 4],
        launch_attempts: std::cell::Cell<usize>,
    }
    impl<'ctx> GrBatchPreview<'ctx> {
        pub fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
            if context.poisoned() {
                return Err(Error::ContextPoisoned);
            }
            let guard = context.enter()?;
            let module = match context.driver.api.load_gr_batch_preview_module() {
                Ok(v) => v,
                Err(e) => return combine(Err(e), guard.finish()),
            };
            let functions = match gr_functions(context, module) {
                Ok(v) => v,
                Err(e) => {
                    let cleanup = context.driver.api.unload(module);
                    if cleanup.is_err() {
                        context.poison();
                        context.retain_driver();
                    }
                    return combine(combine(Err(e), cleanup), guard.finish());
                }
            };
            if let Err(e) = guard.finish() {
                context.poison();
                context.retain_driver();
                return Err(e);
            }
            Ok(Self { context, module: Some(module), functions, launch_attempts: std::cell::Cell::new(0) })
        }
        pub fn inject(&self, tokens: usize, buffers: GrInjectBuffers<'_, '_>) -> Result<()> {
            let GrInjectBuffers { residual, output, inject, candidate } = buffers;
            self.run(Operation::InjectResidual, tokens, &[residual, output, inject, candidate])
        }
        pub(super) fn run(&self, operation: Operation, tokens: usize, buffers: &[&DeviceBuffer<'_>]) -> Result<()> {
            self.run_with_epsilon(operation, tokens, buffers, 0.)
        }
        pub(super) fn run_with_epsilon(
            &self,
            operation: Operation,
            tokens: usize,
            buffers: &[&DeviceBuffer<'_>],
            epsilon: f32,
        ) -> Result<()> {
            if !epsilon.is_finite() || epsilon < 0. {
                return Err(Error::InvalidQwenShape);
            }
            if self.context.poisoned() || self.module.is_none() {
                return Err(Error::ContextPoisoned);
            }
            let (layout, handles) = self.admit_buffers(operation, tokens, buffers)?;
            let kernel = self.functions[slot(operation)?];
            let arguments = Arguments::with_layout(operation, layout, handles, epsilon);
            self.launch_synchronized(kernel, operation, arguments)
        }
        /// Layout, buffer extents and budget admission of one launch; returns the layout and the buffer handles.
        fn admit_buffers(
            &self,
            operation: Operation,
            tokens: usize,
            buffers: &[&DeviceBuffer<'_>],
        ) -> Result<(qwen_ffi::Layout, [ffi::BufferHandle; 9])> {
            let context = self.context;
            let layout = batch_layout(operation, tokens)?;
            if buffers.len() != layout.count {
                return Err(Error::InvalidQwenShape);
            }
            let (handles, bytes) = self.buffer_handles(buffers)?;
            ranges_layout(operation, layout, handles, bytes, false)?;
            if context.allocated_bytes() > context.budget_bytes() {
                return Err(Error::BudgetExceeded);
            }
            Ok((layout, handles))
        }
        fn buffer_handles(&self, buffers: &[&DeviceBuffer<'_>]) -> Result<([ffi::BufferHandle; 9], [usize; 9])> {
            let first = buffers[0].handle.ok_or(Error::ContextPoisoned)?;
            let mut handles = [first; 9];
            let mut bytes = [0; 9];
            for (i, b) in buffers.iter().enumerate() {
                if !std::ptr::eq(self.context, b.context) {
                    return Err(Error::ContextMismatch);
                }
                handles[i] = b.handle.ok_or(Error::ContextPoisoned)?;
                bytes[i] = b.bytes;
            }
            Ok((handles, bytes))
        }
        fn launch_synchronized(
            &self,
            kernel: ffi::FunctionHandle,
            operation: Operation,
            mut arguments: Arguments,
        ) -> Result<()> {
            let context = self.context;
            let guard = context.enter()?;
            let launch = context.driver.api.launch_qwen(kernel, operation, &mut arguments);
            self.launch_attempts.set(self.launch_attempts.get() + 1);
            let sync = context.driver.api.synchronize();
            if sync.is_err() {
                context.poison();
                context.retain_driver();
            }
            let pop = guard.finish();
            if sync.is_err() || pop.is_err() {
                std::mem::forget(arguments);
            }
            combine(combine(launch, sync), pop)
        }
        pub fn close(mut self) -> Result<()> {
            self.unload()
        }
        fn unload(&mut self) -> Result<()> {
            let Some(module) = self.module.take() else {
                return Ok(());
            };
            if self.context.poisoned() {
                self.context.retain_driver();
                return Err(Error::ContextPoisoned);
            }
            let guard = match self.context.enter() {
                Ok(v) => v,
                Err(e) => {
                    self.context.poison();
                    self.context.retain_driver();
                    return Err(e);
                }
            };
            let cleanup = self.context.driver.api.unload(module);
            if cleanup.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            combine(cleanup, guard.finish())
        }
    }
    impl Drop for GrBatchPreview<'_> {
        fn drop(&mut self) {
            let _ = self.unload();
        }
    }
}

impl Context<'_> {
    pub fn gr_batch_inject_residual_f32(&self, tokens: usize, buffers: GrInjectBuffers<'_, '_>) -> Result<()> {
        let GrInjectBuffers { residual, output, inject, candidate } = buffers;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
        {
            let dispatcher = installed::GrBatchPreview::new(self)?;
            let result = dispatcher.run(Operation::InjectResidual, tokens, &[residual, output, inject, candidate]);
            let cleanup = dispatcher.close();
            combine(result, cleanup)
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64",
            feature = "cuda-driver"
        )))]
        {
            let _ = (tokens, residual, output, inject, candidate);
            Err(Error::UnsupportedPlatform)
        }
    }
}

// Private ignored derivative proof entry; shared gamma, per-token R/output.
impl Context<'_> {
    pub fn gr_batch_norm_f32(&self, tokens: usize, epsilon: f32, buffers: GrNormBuffers<'_, '_>) -> Result<()> {
        let GrNormBuffers { residual, gamma, output } = buffers;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
        {
            let dispatcher = installed::GrBatchPreview::new(self)?;
            let result = dispatcher.run_with_epsilon(Operation::Norm, tokens, &[residual, gamma, output], epsilon);
            combine(result, dispatcher.close())
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64",
            feature = "cuda-driver"
        )))]
        {
            let _ = (tokens, residual, gamma, epsilon, output);
            Err(Error::UnsupportedPlatform)
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64", feature = "cuda-driver"))]
pub use installed::GrBatchPreview as GrBatchModule;
