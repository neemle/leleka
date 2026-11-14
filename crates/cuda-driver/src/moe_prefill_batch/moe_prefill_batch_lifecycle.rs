//! `MoePrefillBatch` from `new` and `bring_up` through `begin`, `begin_combine` and `close`, and the launch of its
//! `Command`.
//! Apart from `moe_prefill_batch.rs`, which holds the types and fields.

use super::{
    Bindings, Command, Context, DEQUANTS, Error, Functions, GdnGemm, GdnStream, MOE_BATCH_MAX_TOKENS, MOE_KERNELS,
    MoeBatchCompletion, MoeBatchPrefix, MoeBatchStage, MoeKernel, MoePrefillBatch, MoeRouteBatch, Result, SLOT_BYTES,
    SLOTS, STATUS_BYTES, Step, combine, ffi, linear,
};

impl<'ctx> MoePrefillBatch<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context.allocated_bytes().checked_add(STATUS_BYTES + SLOT_BYTES).is_none_or(|n| n > context.budget) {
            return Err(Error::BudgetExceeded);
        }
        let mut owner =
            Self { context, status: None, slots: None, modules: [None, None], functions: None, failed: false };
        if let Err(error) = owner.bring_up() {
            return combine(Err(error), owner.close_inner());
        }
        Ok(owner)
    }
    fn bring_up(&mut self) -> Result<()> {
        let context = self.context;
        self.status = Some(context.allocate(STATUS_BYTES)?);
        self.slots = Some(context.allocate(SLOT_BYTES)?);
        let guard = context.enter()?;
        let load = self.load_functions();
        let pop = guard.finish();
        if pop.is_err() {
            context.poisoned.set(true);
        }
        self.functions = Some(combine(load, pop)?);
        Ok(())
    }
    fn load_functions(&mut self) -> Result<Functions> {
        let api = &self.context.driver.api;
        let moe = api.load_moe_prefill_module()?;
        self.modules[0] = Some(moe);
        let dequant = api.load_gdn_native_module(true)?;
        self.modules[1] = Some(dequant);
        let mut moe_all = [None; MOE_KERNELS.len()];
        for kernel in MOE_KERNELS {
            moe_all[kernel.index()] = Some(api.moe_prefill_function(moe, kernel)?);
        }
        let mut dequant_all = [None; DEQUANTS.len()];
        for (slot, kernel) in DEQUANTS.into_iter().enumerate() {
            dequant_all[slot] = Some(api.gdn_native_function(dequant, kernel)?);
        }
        Ok(Functions {
            moe: moe_all.map(|f| f.expect("every MoE prefill kernel resolved")),
            dequant: dequant_all.map(|f| f.expect("every dequantizer resolved")),
        })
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
    /// Actual private status and combine-row-map allocations only; every window buffer is caller owned.
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, |status| status.bytes) + self.slots.as_ref().map_or(0, |slots| slots.bytes)
    }
    /// Owned staging only. `gemm` is the closed adapter whose stream carries the whole program; the borrow lasts
    /// through the final drain.
    pub fn begin<'lease>(
        &'lease mut self,
        tokens: usize,
        gemm: &'lease dyn GdnGemm,
    ) -> Result<MoeBatchPrefix<'lease, 'ctx>> {
        self.begin_inner(tokens, gemm, false)
    }
    /// The separate, tiny closed Original-combine program: it runs after the routed down projections of a window
    /// exist, over the products of an already drained `begin` window (`route_weights`, `shared`, `sg` are its
    /// scanned-finite outputs). Only [`MoeBatchPrefix::combine_from`] and `finish` are admitted; no router or
    /// shared recompute. Status slots before `Bo` are written zero (not re-verified here), `Bo` is a complete scan
    /// of the output and, because the row map is a permutation of every routed row, also covers every element of
    /// `dm`: a non-finite `dm` element always yields a non-finite `bo`.
    pub fn begin_combine<'lease>(
        &'lease mut self,
        tokens: usize,
        gemm: &'lease dyn GdnGemm,
    ) -> Result<MoeBatchPrefix<'lease, 'ctx>> {
        self.begin_inner(tokens, gemm, true)
    }
    pub(super) fn begin_inner<'lease>(
        &'lease mut self,
        tokens: usize,
        gemm: &'lease dyn GdnGemm,
        combine_only: bool,
    ) -> Result<MoeBatchPrefix<'lease, 'ctx>> {
        if !(1..=MOE_BATCH_MAX_TOKENS).contains(&tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.status_handle()?;
        let held = reserved(32)?;
        let mut commands = reserved(48)?;
        let stream = gemm.stream();
        commands.push(self.zero_status_command(status, stream)?);
        Ok(MoeBatchPrefix {
            batch: self,
            tokens,
            gemm,
            stream,
            held,
            commands,
            step: if combine_only { Step::Combine } else { Step::Images },
            checks: if combine_only { MoeBatchStage::Bo.slot() } else { 0 },
            refusal: None,
            bindings: Bindings::new(),
            fetch: None,
            combine_only,
        })
    }
    fn zero_status_command<'a>(&self, status: ffi::BufferHandle, stream: GdnStream) -> Result<Command<'a>> {
        let (grid, block) = linear(SLOTS)?;
        Ok(Command::Kernel {
            function: self.functions.as_ref().ok_or(Error::ContextPoisoned)?.moe[MoeKernel::Zero.index()],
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
fn reserved<T>(capacity: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|_| Error::HostAllocation)?;
    Ok(values)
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
impl MoeBatchCompletion {
    /// Earliest non-finite stage, in program order, if any.
    pub fn numerical_refusal(&self) -> Option<MoeBatchStage> {
        self.refusal
    }
    /// Ids (each in `[0, 512)`) and weights (finite) of every row, fully scanned on device.
    pub fn into_route(self) -> std::result::Result<MoeRouteBatch, MoeBatchStage> {
        match (self.refusal, self.route) {
            (Some(stage), _) => Err(stage),
            (None, Some(route)) => Ok(route),
            (None, None) => Err(MoeBatchStage::RouteWeights),
        }
    }
}
