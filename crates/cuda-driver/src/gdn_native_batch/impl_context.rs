//! Moved out of the parent module by STRA-338: impl Context, impl GdnPrefillBatch, impl Command, impl GdnBatchCompletion.

#[allow(unused_imports)]
use super::*;


impl Context<'_> {
    pub fn gdn_prefill_batch(&self) -> Result<GdnPrefillBatch<'_>> {
        GdnPrefillBatch::new(self)
    }
    pub fn gdn_prefill_batch_for_prompt(&self, capacity: usize) -> Result<GdnPrefillBatch<'_>> {
        GdnPrefillBatch::new_capacity(self, capacity)
    }
}

impl<'ctx> GdnPrefillBatch<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(context, GDN_BATCH_MAX_TOKENS)
    }
    pub(super) fn new_capacity(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context
            .allocated_bytes()
            .checked_add(STATUS_BYTES)
            .is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            capacity,
            context,
            status: None,
            modules: [None, None],
            functions: None,
            failed: false,
        };
        let result = (|| {
            owner.status = Some(context.allocate(STATUS_BYTES)?);
            let guard = context.enter()?;
            let load = (|| {
                let api = &context.driver.api;
                let prefill = api.load_gdn_native_module(false)?;
                owner.modules[0] = Some(prefill);
                let dequant = api.load_gdn_native_module(true)?;
                owner.modules[1] = Some(dequant);
                let mut all = [None; KERNELS.len()];
                for kernel in KERNELS {
                    let module = if kernel.is_dequant() {
                        dequant
                    } else {
                        prefill
                    };
                    all[kernel.index()] = Some(api.gdn_native_function(module, kernel)?);
                }
                Ok(Functions {
                    all: all.map(|function| function.expect("every GDN batch kernel resolved")),
                })
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            owner.functions = Some(combine(load, pop)?);
            Ok(())
        })();
        if let Err(error) = result {
            return combine(Err(error), owner.close_inner());
        }
        Ok(owner)
    }
    pub(super) fn status_handle(&self) -> Result<ffi::BufferHandle> {
        if self.is_failed() || self.functions.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let buffer = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != STATUS_BYTES {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(STATUS_BYTES, 4)?;
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handle)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    /// Actual private status allocation only; every row buffer is caller owned.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes)
    }
    /// Owned staging only. Every buffer is borrowed again at its own seam.
    /// `gemm` is the closed adapter whose stream carries the whole program; all
    /// projections of the prefix use it.
    pub fn begin<'lease>(
        &'lease mut self,
        tokens: usize,
        gemm: &'lease dyn GdnGemm,
    ) -> Result<GdnBatchPrefix<'lease, 'ctx>> {
        if !(1..=self.capacity).contains(&tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.status_handle()?;
        let mut held = Vec::new();
        held.try_reserve_exact(48)
            .map_err(|_| Error::HostAllocation)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(64)
            .map_err(|_| Error::HostAllocation)?;
        // The zeroing of the status words is the first command of every drain.
        let (grid, block) = linear(SLOTS)?;
        commands.push(Command::Kernel {
            function: self
                .functions
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .get(Kernel::Zero),
            stream: gemm.stream(),
            grid,
            block,
            args: ffi::GdnPrefillArguments::new(&[
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(SLOTS as u32),
            ])?,
        });
        Ok(GdnBatchPrefix {
            batch: self,
            tokens,
            gemm,
            stream: gemm.stream(),
            held,
            commands,
            step: Step::Images,
            checks: 0,
            refusal: None,
            bindings: Bindings::new(),
            fetch: None,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
impl Command<'_> {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Kernel {
                function,
                stream,
                grid,
                block,
                args,
            } => context
                .driver
                .api
                .launch_gdn_native(*function, *stream, *grid, *block, args),
            Self::Gemm {
                gemm,
                bf16,
                x,
                w,
                y,
                shape,
            } => {
                if *bf16 {
                    gemm.bf16(x, w, y, *shape)
                } else {
                    gemm.f16(x, w, y, *shape)
                }
            }
        }
    }
}
impl GdnBatchCompletion {
    /// Earliest non-finite stage, in program order, if any.
    pub fn numerical_refusal(&self) -> Option<GdnBatchStage> {
        self.refusal
    }
    /// The 30,720-word canonical next history, fully scanned finite on device.
    pub fn into_next_history(self) -> std::result::Result<Box<[f32]>, GdnBatchStage> {
        match (self.refusal, self.next_history) {
            (Some(stage), _) => Err(stage),
            (None, Some(history)) => Ok(history),
            (None, None) => Err(GdnBatchStage::NextHistory),
        }
    }
}
