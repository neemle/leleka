//! Shared-expert workspace: validated queuing of one Qwen operator, and teardown.
//! Teardown frees every buffer and unloads the kernel module under the guard, or leaks them on a poisoned context.

use super::{
    Admission, Arguments, Command, Context, DeviceBuffer, Error, Operation, Result, SharedExpertWorkspace, admission,
    combine, ffi, qwen_ffi,
};

impl<'ctx> SharedExpertWorkspace<'ctx> {
    pub(in super::super) fn append_qwen(
        &self,
        commands: &mut Vec<Command>,
        function: ffi::FunctionHandle,
        operation: Operation,
        buffers: &[&DeviceBuffer<'_>],
    ) -> Result<()> {
        let (_, layout, handles) = admission(
            self.context,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        commands.push(Command::Qwen(
            function,
            operation,
            Box::new(Arguments::with_layout(operation, layout, handles, 0.0)),
        ));
        Ok(())
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.kernels = None;
        let mut result = Ok(());
        for buffer in &mut self.buffers {
            if let Some(buffer) = buffer.take() {
                result = combine(result, release_buffer(self.context, buffer));
            }
        }
        if let Some(module) = self.module.take() {
            result = combine(result, self.unload_module(module));
        }
        result
    }
    /// Unloads the kernel module under the context guard, or leaks it on a poisoned context.
    fn unload_module(&self, module: ffi::ModuleHandle) -> Result<()> {
        let release = if self.context.is_poisoned() {
            self.context.retain_driver();
            Err(Error::ContextPoisoned)
        } else {
            match self.context.enter() {
                Ok(guard) => {
                    let unload = self.context.driver.api.unload(module);
                    let pop = guard.finish();
                    combine(unload, pop)
                }
                Err(error) => Err(error),
            }
        };
        if release.is_err() {
            self.context.poisoned.set(true);
            self.context.retain_driver();
        }
        release
    }
}

/// A buffer is released, or leaked on a poisoned context; a failed release poisons the context.
fn release_buffer<'ctx>(context: &Context<'ctx>, buffer: DeviceBuffer<'ctx>) -> Result<()> {
    let release = if context.is_poisoned() {
        std::mem::forget(buffer);
        Err(Error::ContextPoisoned)
    } else {
        buffer.release()
    };
    if release.is_err() {
        context.poisoned.set(true);
    }
    release
}
