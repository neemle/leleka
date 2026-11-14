//! Residual inject of the native GR batch: stages the blocks, enqueues the inject kernel and scans, and takes the
//! injected result; also closing the batch (module and buffer retirement).

use super::native_command_drain::NativeDrain;
use super::{
    A, Blas, Context, DeviceBuffer, Error, GrNativeBatch, KernelArguments, KernelModule, NativeBatchWorkspace, Result,
    combine, decode, encode, ffi,
};

/// The status words of one command list: their device handle and the zero image that resets them.
#[derive(Clone, Copy)]
struct StatusReset<'a> {
    flags: ffi::BufferHandle,
    zero: &'a [u8],
}

impl<'ctx> GrNativeBatch<'ctx> {
    pub fn inject(&mut self, blocks: &[f32], workspace: &mut NativeBatchWorkspace<'ctx>) -> Result<Box<[f32]>> {
        let blas = self.check_inject(blocks, workspace)?;
        self.stage_blocks(blocks)?;
        let flags = self.handle(14)?;
        let mut args = self.inject_args()?;
        let zero = vec![0u8; 32 * self.tokens];
        let readback = vec![0u8; 32 * self.tokens];
        let context = self.context;
        let guard = context.enter()?;
        let mut eligible = [false; 8];
        let commands = self.inject_commands(blas, StatusReset { flags, zero: &zero }, &mut args, &mut eligible);
        // Original writes the real R bank in place. Any attempted failure
        // retires this bank phase; no retry can add the same block twice.
        // Mere completed numerical refusal does not poison the Context.
        self.phase = 2;
        self.finish(blas, commands, NativeDrain { eligible, zero, arguments: args, readback }, guard)?;
        self.take_injected()
    }
    fn check_inject<'w>(&self, blocks: &[f32], workspace: &'w NativeBatchWorkspace<'ctx>) -> Result<&'w Blas> {
        if self.phase != 1 {
            return Err(Error::InvalidQwenShape);
        }
        workspace.validate_context(self.context)?;
        self.validate(&[])?;
        for (i, buffer) in self.buffers.iter().flatten().enumerate() {
            workspace.reject_alias(self.handle(i)?, buffer.bytes)?;
        }
        let blas = workspace.blas()?;
        if blocks.len() != self.tokens * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if blocks.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidDriverValue("GR micro block finite"));
        }
        Ok(blas)
    }
    fn stage_blocks(&mut self, blocks: &[f32]) -> Result<()> {
        self.buffers[13].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_owned(encode(blocks)?)
    }
    fn inject_args(&self) -> Result<Vec<KernelArguments>> {
        Ok(vec![
            Self::args(vec![
                A::Address(self.handle(0)?),
                A::Address(self.handle(13)?),
                A::Address(self.handle(12)?),
                A::I64(4),
                A::I64(self.tokens as i64),
            ]),
            self.scan(0, 10240, 7)?,
        ])
    }
    fn inject_commands(
        &self,
        blas: &Blas,
        reset: StatusReset<'_>,
        args: &mut [KernelArguments],
        eligible: &mut [bool; 8],
    ) -> Result<()> {
        let StatusReset { flags, zero } = reset;
        self.context.driver.api.copy_from(flags, zero)?;
        // The private vendor stream is NON_BLOCKING: drain all actual
        // legacy uploads/reset before any stream consumer is enqueued.
        self.context.driver.api.synchronize()?;
        self.launch(blas, 3, self.tokens * 10240, &mut args[0])?;
        self.launch(blas, 4, self.tokens * 10240, &mut args[1])?;
        eligible[7] = true;
        Ok(())
    }
    fn take_injected(&mut self) -> Result<Box<[f32]>> {
        let values = decode(self.buffer(0)?)?;
        self.phase = 0;
        Ok(values)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        // Every returned operation drained this model's borrowed stream.
        // Unknown completion already poisoned Context and retains ALL operands.
        if let Some(module) = self.module.take() {
            result = combine(result, Self::retire_module(self.context, module));
        }
        if let Some(scalars) = self.scalars.take() {
            if self.context.is_poisoned() {
                std::mem::forget(scalars);
            }
        }
        for slot in self.buffers.iter_mut().rev() {
            if let Some(buffer) = slot.take() {
                result = combine(result, Self::retire_buffer(self.context, buffer));
            }
        }
        result
    }
    fn retire_module(context: &Context<'ctx>, module: KernelModule) -> Result<()> {
        let closed = if context.is_poisoned() {
            std::mem::forget(module);
            context.retain_driver();
            Err(Error::ContextPoisoned)
        } else {
            match context.enter() {
                Ok(guard) => combine(module.close(), guard.finish()),
                Err(error) => {
                    std::mem::forget(module);
                    Err(error)
                }
            }
        };
        if closed.is_err() {
            context.poison();
            context.retain_driver();
        }
        closed
    }
    fn retire_buffer(context: &Context<'ctx>, buffer: DeviceBuffer<'ctx>) -> Result<()> {
        let closed = if context.is_poisoned() {
            std::mem::forget(buffer);
            context.retain_driver();
            Err(Error::ContextPoisoned)
        } else {
            buffer.release()
        };
        if closed.is_err() {
            context.poison();
            context.retain_driver();
        }
        closed
    }
}
