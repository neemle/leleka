//! Opening and running the batched native GDN prefill: Context constructors, the GdnPrefillBatch owner (status buffer,
//! prefill and dequantization kernels), starting a prefix on a GEMM adapter, launching commands, the completion result.

use super::{
    Bindings, Command, Context, Error, Functions, GDN_BATCH_MAX_TOKENS, GdnBatchCompletion, GdnBatchPrefix,
    GdnBatchStage, GdnGemm, GdnPrefillBatch, GdnStream, KERNELS, Kernel, Result, SLOTS, STATUS_BYTES, Step, combine,
    ffi, linear,
};

/// An empty vector with room for `capacity` elements, or a typed host-allocation failure.
fn reserved<T>(capacity: usize) -> Result<Vec<T>> {
    let mut vector = Vec::new();
    vector.try_reserve_exact(capacity).map_err(|_| Error::HostAllocation)?;
    Ok(vector)
}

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
        if context.allocated_bytes().checked_add(STATUS_BYTES).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self { capacity, context, status: None, modules: [None, None], functions: None, failed: false };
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
        let guard = context.enter()?;
        let load = self.load_functions();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        self.functions = Some(combine(load, pop)?);
        Ok(())
    }
    /// Loads the prefill and dequantization modules (kept in `self.modules`) and resolves every kernel.
    fn load_functions(&mut self) -> Result<Functions> {
        let api = &self.context.driver.api;
        let prefill = api.load_gdn_native_module(false)?;
        self.modules[0] = Some(prefill);
        let dequant = api.load_gdn_native_module(true)?;
        self.modules[1] = Some(dequant);
        let mut all = [None; KERNELS.len()];
        for kernel in KERNELS {
            let module = if kernel.is_dequant() { dequant } else { prefill };
            all[kernel.index()] = Some(api.gdn_native_function(module, kernel)?);
        }
        Ok(Functions { all: all.map(|function| function.expect("every GDN batch kernel resolved")) })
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
        let held = reserved(48)?;
        let mut commands = reserved(64)?;
        // The zeroing of the status words is the first command of every drain.
        commands.push(self.zero_command(status, gemm.stream())?);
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
    /// The command that zeroes the status words on `stream`.
    fn zero_command<'a>(&self, status: ffi::BufferHandle, stream: GdnStream) -> Result<Command<'a>> {
        let (grid, block) = linear(SLOTS)?;
        Ok(Command::Kernel {
            function: self.functions.as_ref().ok_or(Error::ContextPoisoned)?.get(Kernel::Zero),
            stream,
            grid,
            block,
            args: ffi::GdnPrefillArguments::new(&[ffi::KernelArg::Pointer(status), ffi::KernelArg::U32(SLOTS as u32)])?,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}
impl Command<'_> {
    pub(super) fn launch(&mut self, context: &Context<'_>) -> Result<()> {
        match self {
            Self::Kernel { function, stream, grid, block, args } => {
                let geometry = crate::GdnGeometry { grid: *grid, block: *block };
                context.driver.api.launch_gdn_native(*function, *stream, geometry, args)
            }
            Self::Gemm { gemm, bf16, x, w, y, shape } => {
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
