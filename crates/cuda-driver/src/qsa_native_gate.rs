//! Literal selected Original decode F32 sigmoid/multiply, not the DOUBLE fallback
//! or prompt FP16 gate. The caller retains actual full finite readbacks.
use crate::qsa_prompt_attention_ffi::{Arg, Arguments, Module};
use crate::qsa_prompt_kv::checked;
use crate::{Context, DeviceBuffer, Error, NativeBatchWorkspace, Result, combine};

const BYTES: usize = 6144 * 4;
const RESERVE: usize = 128 * 1024 * 1024;
pub struct QsaNativeGate<'ctx> {
    context: &'ctx Context<'ctx>,
    module: Option<Module>,
    failed: bool,
}
impl Context<'_> {
    pub fn qsa_native_gate(&self) -> Result<QsaNativeGate<'_>> {
        QsaNativeGate::new(self)
    }
}
impl<'ctx> QsaNativeGate<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if context
            .allocated_bytes()
            .checked_add(RESERVE)
            .is_none_or(|n| n > context.budget_bytes())
            || context.memory_info()?.0 < RESERVE
        {
            return Err(Error::BudgetExceeded);
        }
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                context.poison();
                context.retain_driver();
                return Err(error);
            }
        };
        let loaded = Module::load(
            include_bytes!("qsa_native_gate.ptx"),
            &[c"leleka_qsa_native_gate"],
        );
        let pop = guard.finish();
        let module = match loaded {
            Ok(module) => {
                if let Err(error) = pop {
                    context.poison();
                    context.retain_driver();
                    std::mem::forget(module);
                    return Err(error);
                }
                module
            }
            Err(error) => {
                if pop.is_err() {
                    context.poison();
                    context.retain_driver();
                }
                return combine(Err(error), pop);
            }
        };
        let owner = Self {
            context,
            module: Some(module),
            failed: false,
        };
        if context.memory_info()?.0 < RESERVE {
            return combine(Err(Error::BudgetExceeded), owner.close());
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        0
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.module.is_none()
    }
    /// All three inputs are real whole6144-word owners; `gate` is the exact
    /// per-head second half extracted from the real12288-word Q projection.
    /// Shape admission is not a source/finite/current-row certificate.
    pub fn apply(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        attention: &DeviceBuffer<'_>,
        gate: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        workspace.validate_context(self.context)?;
        checked(self.context, attention, BYTES)?;
        checked(self.context, gate, BYTES)?;
        checked(self.context, output, BYTES)?;
        let handles = [
            attention.handle.ok_or(Error::ContextPoisoned)?,
            gate.handle.ok_or(Error::ContextPoisoned)?,
            output.handle.ok_or(Error::ContextPoisoned)?,
        ];
        for (i, h) in handles.iter().enumerate() {
            workspace.reject_alias(*h, BYTES)?;
            for other in &handles[..i] {
                if h.overlaps(BYTES, *other, BYTES) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        let mut arguments = Arguments::new(vec![
            Arg::U64(handles[0].qwen_address()),
            Arg::U64(handles[1].qwen_address()),
            Arg::U64(handles[2].qwen_address()),
        ])?;
        let blas = workspace.blas()?;
        let guard = match self.context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.failed = true;
                workspace.mark_failed();
                self.context.poison();
                self.context.retain_driver();
                return Err(error);
            }
        };
        let dependency = self.context.driver.api.synchronize();
        let launch = dependency.and_then(|()| {
            self.module.as_ref().ok_or(Error::ContextPoisoned)?.launch(
                0,
                [24, 1, 1],
                256,
                0,
                blas.stream(),
                &mut arguments,
            )
        });
        let sync = blas.synchronize();
        let pop = guard.finish();
        if sync.is_err() || pop.is_err() {
            std::mem::forget(arguments);
        }
        if launch.is_err() || sync.is_err() || pop.is_err() {
            self.failed = true;
            workspace.mark_failed();
            self.context.retain_driver();
        }
        combine(combine(launch, sync), pop)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let Some(module) = self.module.take() else {
            return Ok(());
        };
        if self.context.is_poisoned() {
            std::mem::forget(module);
            self.context.retain_driver();
            return Err(Error::ContextPoisoned);
        }
        let guard = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.context.poison();
                self.context.retain_driver();
                std::mem::forget(module);
                return Err(e);
            }
        };
        let close = module.close();
        let pop = guard.finish();
        if close.is_err() || pop.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        combine(close, pop)
    }
}
impl Drop for QsaNativeGate<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
