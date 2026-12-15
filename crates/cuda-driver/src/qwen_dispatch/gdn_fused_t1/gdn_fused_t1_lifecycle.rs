//! `GdnFusedT1` from `new` and `open` through `load_functions`, `begin` and `close`, and the `GdnFusedCompletion`
//! result.
//! Apart from `gdn_fused_t1.rs`, which holds the types and fields.

use super::{
    Bindings, CandidateWords, Command, Context, Error, FUSED_KERNELS, FusedKernel, GdnFusedCompletion, GdnFusedPrefix,
    GdnFusedStage, GdnFusedT1, RESERVE, Result, SLOTS, STATUS_BYTES, Step, combine, ffi, linear,
};

impl<'ctx> GdnFusedT1<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let required = STATUS_BYTES + RESERVE;
        if context.allocated_bytes().checked_add(required).is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { context, status: None, module: None, functions: None, failed: false };
        let result = owner.open();
        if let Err(error) = result {
            return combine(Err(error), owner.close_inner());
        }
        Ok(owner)
    }
    /// Allocates the status buffer and loads the kernels under the context; the restore failing poisons it.
    fn open(&mut self) -> Result<()> {
        let context = self.context;
        self.status = Some(context.allocate(STATUS_BYTES)?);
        let guard = context.enter().inspect_err(|_| {
            self.failed = true;
            context.poisoned.set(true);
        })?;
        let load = self.load_functions();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        self.functions = Some(combine(load, pop)?);
        if context.memory_info()?.0 < RESERVE {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// Loads the fused module (kept in `self.module`) and resolves every kernel of it.
    fn load_functions(&mut self) -> Result<[ffi::FunctionHandle; FUSED_KERNELS.len()]> {
        let api = &self.context.driver.api;
        let module = api.load_gdn_fused_t1_module()?;
        self.module = Some(module);
        let mut all = [None; FUSED_KERNELS.len()];
        for kernel in FUSED_KERNELS {
            all[kernel.index()] = Some(api.gdn_fused_t1_function(module, kernel)?);
        }
        Ok(all.map(|f| f.expect("every fused GDN T1 kernel resolved")))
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
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::ContextMismatch);
        }
        self.status_handle().map(|_| ())
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    /// Actual private status allocation only; every window buffer is caller owned.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes)
    }
    /// Owned staging only. The whole program runs on the context's default stream; the borrow lasts through the
    /// final drain.
    pub fn begin<'lease>(&'lease mut self) -> Result<GdnFusedPrefix<'lease, 'ctx>> {
        let status = self.status_handle()?;
        let mut held = Vec::new();
        held.try_reserve_exact(24).map_err(|_| Error::HostAllocation)?;
        let mut commands = Vec::new();
        commands.try_reserve_exact(24).map_err(|_| Error::HostAllocation)?;
        let (grid, block) = linear(SLOTS)?;
        commands.push(Command {
            function: self.functions.as_ref().ok_or(Error::ContextPoisoned)?[FusedKernel::Zero.index()],
            grid,
            block,
            args: ffi::GdnPrefillArguments::new(&[ffi::KernelArg::Pointer(status), ffi::KernelArg::U32(SLOTS as u32)])?,
        });
        Ok(GdnFusedPrefix {
            batch: self,
            held,
            commands,
            step: Step::Inputs,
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
impl GdnFusedCompletion {
    /// Earliest non-finite stage, in program order, if any.
    pub fn numerical_refusal(&self) -> Option<GdnFusedStage> {
        self.refusal
    }
    /// The candidate `(state [128][48][128], history [10240][3])`, both fully scanned on device.
    pub fn into_fetched(self) -> std::result::Result<CandidateWords, GdnFusedStage> {
        match (self.refusal, self.fetched) {
            (Some(stage), _) => Err(stage),
            (None, Some(values)) => Ok(values),
            (None, None) => Err(GdnFusedStage::State),
        }
    }
}
