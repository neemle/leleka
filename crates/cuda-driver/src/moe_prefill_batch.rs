//! Closed batched MoE router + shared-expert program of the Strata PREFILL path
//! (STRA-169, option B), whole micro-window of `T` rows per drain.
//!
//! Original program (engine/strata/src/prefill/prefill.cpp, MoE half):
//!   BF16 router GEMM over the whole window (`bf16_proj(wr, mixed_bf, logits)`, + lo pass when enabled)
//!   -> `route()` = `route_kernel<16>` (warp per token, plain `expf`) -> ids/weights
//!   -> shared expert: native gate / up (dequantized GGUF blocks -> FP16 GEMM from `mixed_h`),
//!      `swiglu_pair` (FP16 H with saturation), native down (FP16 GEMM from H)
//!   -> shared scalar gate `sg = mixed_bf . wgi` (BF16 GEMM with N = 1, + lo pass)
//!   -> optionally `moe_combine`: bo = sum_k fmaf(w_k, Dm[slot_k]) + shared * sigmoid(sg).
//! The kernels are the verbatim text of `kernels.cu` (see `offline_moe_prefill_kernel.cu`); the dequantizers are the
//! pinned `gdn_native_batch` module (`dequant_bf16.cu` group32); the GEMMs are the closed adapter behind
//! [`GdnGemm`]. The decode/T1 router and the f64 shared-tail combine are NOT touched.
//!
//! Safety shape (same as `gdn_native_batch.rs`): caller-owned exact buffers, pairwise-disjoint roles, one complete
//! finite scan per stage into one status word, ONE drain on the adapter's stream with context fences before the first
//! launch and before any D2H, earliest-stage refusal, completion uncertainty poisons the context and leaks the owners.
//! The route ids/weights reach the host only after a clean complete drain.
use super::gdn_native_batch::{
    GdnGemm, GdnNativeFormat, GdnStream, GemmShape, Kernel as DequantKernel,
};
use super::*;

/// Most rows of one window (the closed adapters' micro-window bound).
pub const MOE_BATCH_MAX_TOKENS: usize = 64;

const N: usize = 2560;
const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const FF: usize = 640;
const SLOTS: usize = 9;
const STATUS_BYTES: usize = SLOTS * 4;
/// Private combine row map: `[10 * MOE_BATCH_MAX_TOKENS]` i32.
const SLOT_BYTES: usize = SELECTED * MOE_BATCH_MAX_TOKENS * F32;
const F32: usize = 4;
const F16: usize = 2;
/// Largest dequantized shared matrix (gate / up / down: 640 x 2560 values) in FP16 bytes.
pub const MOE_BATCH_SCRATCH_BYTES: usize = FF * N * F16;

// ------------------------------------------------------------------ asset
// A privately pinned, candidate-only PTX image produced offline by the toolchain owner from
// `offline_moe_prefill_kernel.cu`:  nvcc -ptx -O3 -arch=sm_120 offline_moe_prefill_kernel.cu -o offline_moe_prefill.ptx
// It does not join the production `Operation` table. Until the pins below are filled in, `prefill_asset()` refuses
// (fail closed); no digest is invented here.

// TODO-ROOT: exact byte length (without the trailing NUL) of offline_moe_prefill.ptx.
const MOE_PTX_LEN: usize = 71011;
// TODO-ROOT: sha256 of offline_moe_prefill.ptx (without the trailing NUL).
const MOE_PTX_SHA256: [u8; 32] = [
    7, 94, 244, 56, 205, 182, 33, 21, 5, 70, 219, 239, 248, 245, 230, 253, 196, 170, 235, 194, 231,
    250, 16, 153, 230, 204, 110, 255, 63, 91, 111, 52,
];

fn pinned(ptx: &'static [u8], len: usize, digest: [u8; 32]) -> Result<&'static [u8]> {
    if ptx.last() != Some(&0)
        || !ptx[..ptx.len() - 1].is_ascii()
        || ptx[..ptx.len() - 1].contains(&0)
    {
        return Err(Error::InvalidDriverValue("MoE prefill artifact encoding"));
    }
    let body = &ptx[..ptx.len() - 1];
    if len == 0 || digest == [0; 32] {
        return Err(Error::InvalidDriverValue(
            "MoE prefill artifact pin is unset (TODO-ROOT)",
        ));
    }
    if body.len() != len || crate::qwen_ffi::sha256(body) != digest {
        return Err(Error::InvalidDriverValue("MoE prefill artifact digest"));
    }
    Ok(ptx)
}
pub(crate) fn prefill_asset() -> Result<&'static [u8]> {
    pinned(
        concat!(include_str!("offline_moe_prefill.ptx"), "\0").as_bytes(),
        MOE_PTX_LEN,
        MOE_PTX_SHA256,
    )
}

// ------------------------------------------------------------------ kernel table
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MoeKernel {
    Zero,
    FiniteF32,
    FiniteF16,
    MixedPack,
    Route,
    SwigluPair,
    Combine,
}
const MOE_KERNELS: [MoeKernel; 7] = [
    MoeKernel::Zero,
    MoeKernel::FiniteF32,
    MoeKernel::FiniteF16,
    MoeKernel::MixedPack,
    MoeKernel::Route,
    MoeKernel::SwigluPair,
    MoeKernel::Combine,
];
impl MoeKernel {
    pub(crate) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Self::Zero => c"leleka_moe_prefill_zero",
            Self::FiniteF32 => c"leleka_moe_prefill_finite_f32",
            Self::FiniteF16 => c"leleka_moe_prefill_finite_f16",
            Self::MixedPack => c"leleka_moe_prefill_mixed_pack",
            Self::Route => c"leleka_moe_prefill_route",
            Self::SwigluPair => c"leleka_moe_prefill_swiglu_pair",
            Self::Combine => c"leleka_moe_prefill_combine",
        }
    }
    const fn index(self) -> usize {
        self as usize
    }
}
/// The six pinned dequantizers, indexed by [`format_index`].
const DEQUANTS: [DequantKernel; 6] = [
    DequantKernel::DequantQ8_0,
    DequantKernel::DequantQ4K,
    DequantKernel::DequantQ5K,
    DequantKernel::DequantQ6K,
    DequantKernel::DequantIq4Nl,
    DequantKernel::DequantIq4Xs,
];
const fn format_index(format: GdnNativeFormat) -> usize {
    match format {
        GdnNativeFormat::Q8_0 => 0,
        GdnNativeFormat::Q4K => 1,
        GdnNativeFormat::Q5K => 2,
        GdnNativeFormat::Q6K => 3,
        GdnNativeFormat::Iq4Nl => 4,
        GdnNativeFormat::Iq4Xs => 5,
    }
}

/// 1-D launch of 256-thread blocks covering `n` items.
fn linear(n: usize) -> Result<([u32; 3], [u32; 3])> {
    let blocks = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
    Ok(([blocks.max(1), 1, 1], [256, 1, 1]))
}

// ------------------------------------------------------------------ stages
/// Full-buffer finite stages, in the fixed program order. A status slot is the position of the stage, so the
/// earliest set slot is the earliest refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeBatchStage {
    /// FP16 image of `mixed`.
    MixedH,
    /// Router logits `[t][512]`.
    Logits,
    /// Renormalized top-10 route weights `[t][10]`.
    RouteWeights,
    /// Shared gate projection `[t][640]`.
    SGate,
    /// Shared up projection `[t][640]`.
    SUp,
    /// FP16 SwiGLU product `[t][640]`.
    ShH,
    /// Shared down projection `[t][2560]`.
    Shared,
    /// Shared scalar gate logits `[t]`.
    Sg,
    /// The combined output `[t][2560]`.
    Bo,
}
const STAGES: [MoeBatchStage; SLOTS] = [
    MoeBatchStage::MixedH,
    MoeBatchStage::Logits,
    MoeBatchStage::RouteWeights,
    MoeBatchStage::SGate,
    MoeBatchStage::SUp,
    MoeBatchStage::ShH,
    MoeBatchStage::Shared,
    MoeBatchStage::Sg,
    MoeBatchStage::Bo,
];
impl MoeBatchStage {
    const fn slot(self) -> usize {
        self as usize
    }
    /// Number of scanned elements of the whole buffer for `tokens` rows.
    pub const fn elements(self, tokens: usize) -> usize {
        match self {
            Self::MixedH | Self::Shared | Self::Bo => tokens * N,
            Self::Logits => tokens * EXPERTS,
            Self::RouteWeights => tokens * SELECTED,
            Self::SGate | Self::SUp | Self::ShH => tokens * FF,
            Self::Sg => tokens,
        }
    }
    const fn is_half(self) -> bool {
        matches!(self, Self::MixedH | Self::ShH)
    }
    fn bytes(self, tokens: usize) -> usize {
        self.elements(tokens) * if self.is_half() { F16 } else { F32 }
    }
}

/// Used slots are exactly 0 (finite) or 1 (non-finite); unused slots must be zero. Anything else is a driver
/// witness error, never a numerical refusal.
fn decode_statuses(bytes: &[u8], checks: usize) -> Result<Option<MoeBatchStage>> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    let mut refusal = None;
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*word);
        if value & !1 != 0 || (i >= checks && value != 0) {
            return Err(Error::InvalidDriverValue("MoE batch numeric witness"));
        }
        if value != 0 && refusal.is_none() {
            refusal = Some(STAGES[i]);
        }
    }
    Ok(refusal)
}

/// The fixed program order. `ready` admits exactly the next step; `Combine` is the only optional one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Images,
    Router,
    Gate,
    Up,
    Swiglu,
    Down,
    Scalar,
    Combine,
    Done,
}
impl Step {
    const fn next(self) -> Self {
        match self {
            Self::Images => Self::Router,
            Self::Router => Self::Gate,
            Self::Gate => Self::Up,
            Self::Up => Self::Swiglu,
            Self::Swiglu => Self::Down,
            Self::Down => Self::Scalar,
            Self::Scalar => Self::Combine,
            Self::Combine | Self::Done => Self::Done,
        }
    }
}

// ------------------------------------------------------------------ bindings
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Mixed,
    MixedH,
    MixedBf,
    MixedBfLo,
    RouterW,
    Logits,
    Ids,
    Weights,
    GateW,
    UpW,
    DownW,
    ScalarW,
    Scratch,
    SGate,
    SUp,
    ShH,
    Shared,
    Sg,
    Dm,
    Slot,
    Bo,
}
const ROLES: usize = Role::Bo as usize + 1;
#[derive(Clone, Copy)]
struct Bindings {
    slots: [Option<(ffi::BufferHandle, usize)>; ROLES],
}
impl Bindings {
    fn new() -> Self {
        Self {
            slots: [None; ROLES],
        }
    }
    fn bind(&mut self, role: Role, handle: ffi::BufferHandle, bytes: usize) -> Result<()> {
        if let Some((bound, size)) = self.slots[role as usize] {
            return if bound == handle && size == bytes {
                Ok(())
            } else {
                Err(Error::InvalidQwenShape)
            };
        }
        for (other, size) in self.slots.iter().flatten() {
            if handle.overlaps(bytes, *other, *size) {
                return Err(Error::OutputAliasesInput);
            }
        }
        self.slots[role as usize] = Some((handle, bytes));
        Ok(())
    }
    fn get(&self, role: Role) -> Result<(ffi::BufferHandle, usize)> {
        self.slots[role as usize].ok_or(Error::InvalidQwenShape)
    }
}

// ------------------------------------------------------------------ owner
struct Functions {
    moe: [ffi::FunctionHandle; MOE_KERNELS.len()],
    dequant: [ffi::FunctionHandle; DEQUANTS.len()],
}

/// Persistent owner of the status allocation, both pinned modules and every kernel handle. Create and charge it
/// before lazy cache growth.
pub struct MoePrefillBatch<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    slots: Option<DeviceBuffer<'ctx>>,
    modules: [Option<ffi::ModuleHandle>; 2],
    functions: Option<Functions>,
    failed: bool,
}

impl Context<'_> {
    pub fn moe_prefill_batch(&self) -> Result<MoePrefillBatch<'_>> {
        MoePrefillBatch::new(self)
    }
}

impl<'ctx> MoePrefillBatch<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if context
            .allocated_bytes()
            .checked_add(STATUS_BYTES + SLOT_BYTES)
            .is_none_or(|n| n > context.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            status: None,
            slots: None,
            modules: [None, None],
            functions: None,
            failed: false,
        };
        let result = (|| {
            owner.status = Some(context.allocate(STATUS_BYTES)?);
            owner.slots = Some(context.allocate(SLOT_BYTES)?);
            let guard = context.enter()?;
            let load = (|| {
                let api = &context.driver.api;
                let moe = api.load_moe_prefill_module()?;
                owner.modules[0] = Some(moe);
                let dequant = api.load_gdn_native_module(true)?;
                owner.modules[1] = Some(dequant);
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
    fn status_handle(&self) -> Result<ffi::BufferHandle> {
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
        self.status.as_ref().map_or(0, |status| status.bytes)
            + self.slots.as_ref().map_or(0, |slots| slots.bytes)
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
    fn begin_inner<'lease>(
        &'lease mut self,
        tokens: usize,
        gemm: &'lease dyn GdnGemm,
        combine_only: bool,
    ) -> Result<MoeBatchPrefix<'lease, 'ctx>> {
        if !(1..=MOE_BATCH_MAX_TOKENS).contains(&tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.status_handle()?;
        let mut held = Vec::new();
        held.try_reserve_exact(32)
            .map_err(|_| Error::HostAllocation)?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(48)
            .map_err(|_| Error::HostAllocation)?;
        let (grid, block) = linear(SLOTS)?;
        let stream = gemm.stream();
        commands.push(Command::Kernel {
            function: self.functions.as_ref().ok_or(Error::ContextPoisoned)?.moe
                [MoeKernel::Zero.index()],
            stream,
            grid,
            block,
            args: ffi::GdnPrefillArguments::new(&[
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(SLOTS as u32),
            ])?,
        });
        Ok(MoeBatchPrefix {
            batch: self,
            tokens,
            gemm,
            stream,
            held,
            commands,
            step: if combine_only {
                Step::Combine
            } else {
                Step::Images
            },
            checks: if combine_only {
                MoeBatchStage::Bo.slot()
            } else {
                0
            },
            refusal: None,
            bindings: Bindings::new(),
            fetch: None,
            combine_only,
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}

// ------------------------------------------------------------------ commands
enum Command<'lease> {
    Kernel {
        function: ffi::FunctionHandle,
        stream: GdnStream,
        grid: [u32; 3],
        block: [u32; 3],
        args: ffi::GdnPrefillArguments,
    },
    Gemm {
        gemm: &'lease dyn GdnGemm,
        bf16: bool,
        x: &'lease DeviceBuffer<'lease>,
        w: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
        shape: GemmShape,
    },
}
impl Command<'_> {
    fn launch(&mut self, context: &Context<'_>) -> Result<()> {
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

// ------------------------------------------------------------------ prefix
/// Fixed ordered prefix. No command is launched by construction or appending; the whole prefix runs at `finish`.
pub struct MoeBatchPrefix<'lease, 'ctx> {
    batch: &'lease mut MoePrefillBatch<'ctx>,
    tokens: usize,
    gemm: &'lease dyn GdnGemm,
    stream: GdnStream,
    held: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command<'lease>>,
    step: Step,
    checks: usize,
    refusal: Option<Error>,
    bindings: Bindings,
    fetch: Option<(ffi::BufferHandle, ffi::BufferHandle)>,
    combine_only: bool,
}

/// The validated top-10 route of every row of a clean window, row-major `[t][10]`.
pub struct MoeRouteBatch {
    pub ids: Box<[i32]>,
    pub weights: Box<[f32]>,
}
/// Completed drain. A numerical refusal withholds the route.
pub struct MoeBatchCompletion {
    refusal: Option<MoeBatchStage>,
    route: Option<MoeRouteBatch>,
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

impl<'lease, 'ctx> MoeBatchPrefix<'lease, 'ctx> {
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.batch.status_handle()?;
        Ok(())
    }
    fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    fn moe_function(&self, kernel: MoeKernel) -> Result<ffi::FunctionHandle> {
        Ok(self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .moe[kernel.index()])
    }
    /// Admit one caller buffer under `role`. `bytes` is the exact size unless `at_least`, in which case the whole
    /// allocation is bound.
    fn bind(
        &mut self,
        role: Role,
        buffer: &'lease DeviceBuffer<'lease>,
        bytes: usize,
        at_least: bool,
    ) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.batch.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if bytes == 0 || (at_least && buffer.bytes < bytes) || (!at_least && buffer.bytes != bytes)
        {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(buffer.bytes, 4)?;
        let status = self.batch.status_handle()?;
        if handle.overlaps(buffer.bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        self.bindings.bind(role, handle, buffer.bytes)?;
        if !self.held.iter().any(|held| std::ptr::eq(*held, buffer)) {
            self.held.push(buffer);
        }
        Ok(handle)
    }
    fn push_kernel(
        &mut self,
        kernel: MoeKernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self.moe_function(kernel)?;
        self.push_function(function, geometry, args)
    }
    fn push_function(
        &mut self,
        function: ffi::FunctionHandle,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        self.commands.push(Command::Kernel {
            function,
            stream: self.stream,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    fn status_word(&self, stage: MoeBatchStage) -> Result<ffi::BufferHandle> {
        self.batch
            .status_handle()?
            .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the stage's own status word. Stages are
    /// scanned strictly in program order.
    fn scan(&mut self, stage: MoeBatchStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        let elements = stage.elements(self.tokens);
        if bytes != stage.bytes(self.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status = self.status_word(stage)?;
        let kernel = if stage.is_half() {
            MoeKernel::FiniteF16
        } else {
            MoeKernel::FiniteF32
        };
        self.push_kernel(
            kernel,
            linear(elements)?,
            &[
                ffi::KernelArg::Pointer(handle),
                ffi::KernelArg::Pointer(status),
                ffi::KernelArg::U32(u32::try_from(elements).map_err(|_| Error::InvalidQwenShape)?),
            ],
        )?;
        self.checks = stage.slot() + 1;
        Ok(())
    }
    fn handle(&self, role: Role) -> Result<ffi::BufferHandle> {
        Ok(self.bindings.get(role)?.0)
    }
    fn buffer_ref(&self, role: Role) -> Result<&'lease DeviceBuffer<'lease>> {
        let handle = self.handle(role)?;
        self.held
            .iter()
            .copied()
            .find(|buffer| buffer.handle == Some(handle))
            .ok_or(Error::InvalidQwenShape)
    }

    // ---------------------------------------------------------------- images
    /// Original tail of `gr_mix_kernel`: the FP16 image, the BF16 hi image and (when given) the BF16 lo image of an
    /// f32 `mixed` `[tokens][2560]`, then the FP16 image scan.
    pub fn pack_mixed(
        &mut self,
        mixed: &'lease DeviceBuffer<'lease>,
        mixed_h: &'lease DeviceBuffer<'lease>,
        mixed_bf: &'lease DeviceBuffer<'lease>,
        mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Images)?;
            let t = self.tokens;
            let source = self.bind(Role::Mixed, mixed, t * N * F32, false)?;
            let h = self.bind(Role::MixedH, mixed_h, t * N * F16, false)?;
            let bf = self.bind(Role::MixedBf, mixed_bf, t * N * F16, false)?;
            let lo = match mixed_bf_lo {
                Some(buffer) => ffi::KernelArg::Pointer(self.bind(
                    Role::MixedBfLo,
                    buffer,
                    t * N * F16,
                    false,
                )?),
                None => ffi::KernelArg::NullPointer,
            };
            self.push_kernel(
                MoeKernel::MixedPack,
                linear(t * N)?,
                &[
                    ffi::KernelArg::Pointer(source),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(bf),
                    lo,
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- router
    /// BF16 router over the whole window: `logits[t][512] = mixed_bf . W^T` (hi pass with `beta = 0`, then the lo
    /// pass accumulated with `beta = 1` when the lo image was given), the logits scan, the verbatim `route_kernel`
    /// into `ids` / `weights` `[t][10]`, and the weights scan. `router_w` is the exact BF16 `[512][2560]` matrix.
    pub fn route(
        &mut self,
        router_w: &'lease DeviceBuffer<'lease>,
        logits: &'lease DeviceBuffer<'lease>,
        ids: &'lease DeviceBuffer<'lease>,
        weights: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Router)?;
            let t = self.tokens;
            self.bind(Role::RouterW, router_w, EXPERTS * N * F16, false)?;
            let logits_h = self.bind(Role::Logits, logits, t * EXPERTS * F32, false)?;
            let ids_h = self.bind(Role::Ids, ids, t * SELECTED * F32, false)?;
            let weights_h = self.bind(Role::Weights, weights, t * SELECTED * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            let shape = |beta| GemmShape {
                tokens: t,
                rows: EXPERTS,
                depth: N,
                ldy: EXPERTS,
                y_offset: 0,
                beta,
            };
            self.commands.push(Command::Gemm {
                gemm: self.gemm,
                bf16: true,
                x,
                w: router_w,
                y: logits,
                shape: shape(0.0),
            });
            if let Some(lo) = lo {
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x: lo,
                    w: router_w,
                    y: logits,
                    shape: shape(1.0),
                });
            }
            self.scan(MoeBatchStage::Logits, Role::Logits)?;
            self.push_kernel(
                MoeKernel::Route,
                ([t.div_ceil(8) as u32, 1, 1], [256, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(logits_h),
                    ffi::KernelArg::Pointer(ids_h),
                    ffi::KernelArg::Pointer(weights_h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::RouteWeights, Role::Weights)?;
            self.fetch = Some((ids_h, weights_h));
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- shared expert
    /// Dequantize the exact GGUF matrix to FP16 scratch (one thread per 32-value group) and enqueue
    /// `Y[t][rows] = X . W^T` through the adapter.
    #[allow(clippy::too_many_arguments)] // The fixed operands of one native projection.
    fn project_native(
        &mut self,
        format: GdnNativeFormat,
        weights: (Role, &'lease DeviceBuffer<'lease>),
        scratch: &'lease DeviceBuffer<'lease>,
        activation: Role,
        output: (Role, &'lease DeviceBuffer<'lease>),
        rows: usize,
        depth: usize,
        output_bytes: usize,
    ) -> Result<()> {
        let t = self.tokens;
        let matrix = format.matrix_bytes(rows, depth)?;
        let half_bytes = rows * depth * F16;
        let blocks = self.bind(weights.0, weights.1, matrix, false)?;
        let scratch_handle = self.bind(Role::Scratch, scratch, half_bytes, true)?;
        self.bind(output.0, output.1, output_bytes, false)?;
        let groups_per_row = depth / 32;
        let function = self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .dequant[format_index(format)];
        self.push_function(
            function,
            linear(rows * groups_per_row)?,
            &[
                ffi::KernelArg::Pointer(blocks),
                ffi::KernelArg::I64(format.matrix_bytes(1, depth)? as i64),
                ffi::KernelArg::I64(0),
                ffi::KernelArg::I64(rows as i64),
                ffi::KernelArg::I64(groups_per_row as i64),
                ffi::KernelArg::Pointer(scratch_handle),
            ],
        )?;
        let x = self.buffer_ref(activation)?;
        self.commands.push(Command::Gemm {
            gemm: self.gemm,
            bf16: false,
            x,
            w: scratch,
            y: output.1,
            shape: GemmShape {
                tokens: t,
                rows,
                depth,
                ldy: rows,
                y_offset: 0,
                beta: 0.0,
            },
        });
        Ok(())
    }
    /// `ffn_gate_shexp`: native dequant + FP16 GEMM from `mixed_h` into `sgate[t][640]`; then its scan.
    pub fn shared_gate(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        sgate: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gate)?;
            let bytes = self.tokens * FF * F32;
            self.project_native(
                format,
                (Role::GateW, weights),
                scratch,
                Role::MixedH,
                (Role::SGate, sgate),
                FF,
                N,
                bytes,
            )?;
            self.scan(MoeBatchStage::SGate, Role::SGate)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `ffn_up_shexp`: the same into `sup[t][640]`; then its scan.
    pub fn shared_up(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        sup: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Up)?;
            let bytes = self.tokens * FF * F32;
            self.project_native(
                format,
                (Role::UpW, weights),
                scratch,
                Role::MixedH,
                (Role::SUp, sup),
                FF,
                N,
                bytes,
            )?;
            self.scan(MoeBatchStage::SUp, Role::SUp)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `swiglu_pair`: `H[t][640] = hf_sat(silu(sgate) * sup)` as FP16; then its scan.
    pub fn swiglu(&mut self, sh_h: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::Swiglu)?;
            let t = self.tokens;
            let gate = self.handle(Role::SGate)?;
            let up = self.handle(Role::SUp)?;
            let h = self.bind(Role::ShH, sh_h, t * FF * F16, false)?;
            self.push_kernel(
                MoeKernel::SwigluPair,
                linear(t * FF)?,
                &[
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(up),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(MoeBatchStage::ShH, Role::ShH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `ffn_down_shexp`: native dequant + FP16 GEMM from the FP16 H into `shared[t][2560]`; then its scan.
    pub fn shared_down(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        shared: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Down)?;
            let bytes = self.tokens * N * F32;
            self.project_native(
                format,
                (Role::DownW, weights),
                scratch,
                Role::ShH,
                (Role::Shared, shared),
                N,
                FF,
                bytes,
            )?;
            self.scan(MoeBatchStage::Shared, Role::Shared)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Shared scalar gate: BF16 `sg[t] = mixed_bf . wgi` with `N = 1` (hi pass `beta = 0`, then the lo pass with
    /// `beta = 1` when given); then its scan. `scalar_w` is the exact BF16 `[2560]` vector.
    pub fn shared_scalar(
        &mut self,
        scalar_w: &'lease DeviceBuffer<'lease>,
        sg: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Scalar)?;
            let t = self.tokens;
            self.bind(Role::ScalarW, scalar_w, N * F16, false)?;
            self.bind(Role::Sg, sg, t * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            let shape = |beta| GemmShape {
                tokens: t,
                rows: 1,
                depth: N,
                ldy: 1,
                y_offset: 0,
                beta,
            };
            self.commands.push(Command::Gemm {
                gemm: self.gemm,
                bf16: true,
                x,
                w: scalar_w,
                y: sg,
                shape: shape(0.0),
            });
            if let Some(lo) = lo {
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x: lo,
                    w: scalar_w,
                    y: sg,
                    shape: shape(1.0),
                });
            }
            self.scan(MoeBatchStage::Sg, Role::Sg)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- combine (optional)
    /// `moe_combine`: `bo[t][d] = sum_k fmaf(w[t][k], Dm[slot[t][k]][d]) + shared[t][d] * sigmoid(sg[t])`. `dm` is
    /// the exact `[10 * t][2560]` f32 routed-down matrix, `slot` the HOST row map `[t][10]`: it must be a permutation
    /// of `0..10 * t` (the original's expert-sorted slot assignment) and is checked here, then copied into the
    /// owner's private device map, so the combine can never read outside `dm`. `bo` is the output. Optional: a window
    /// may finish without it.
    pub fn combine(
        &mut self,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = if self.combine_only {
            Err(Error::InvalidQwenShape)
        } else {
            self.combine_body(dm, slot, bo)
        };
        self.latch(result)
    }
    /// The combine-only program's single step (`begin_combine`): the same `moe_combine` over the caller-lent
    /// products of a drained window. `route_weights` is the exact `[t][10]` f32 route-weight buffer, `shared` the
    /// exact `[t][2560]` f32 shared output and `sg` the exact `[t]` f32 scalar-gate logits.
    pub fn combine_from(
        &mut self,
        route_weights: &'lease DeviceBuffer<'lease>,
        shared: &'lease DeviceBuffer<'lease>,
        sg: &'lease DeviceBuffer<'lease>,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            if !self.combine_only {
                return Err(Error::InvalidQwenShape);
            }
            self.ready(Step::Combine)?;
            let t = self.tokens;
            self.bind(Role::Weights, route_weights, t * SELECTED * F32, false)?;
            self.bind(Role::Shared, shared, t * N * F32, false)?;
            self.bind(Role::Sg, sg, t * F32, false)?;
            self.combine_body(dm, slot, bo)
        })();
        self.latch(result)
    }
    fn combine_body(
        &mut self,
        dm: &'lease DeviceBuffer<'lease>,
        slot: &[i32],
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        self.ready(Step::Combine)?;
        let t = self.tokens;
        check_slot_map(slot, t)?;
        let w = self.handle(Role::Weights)?;
        let shared = self.handle(Role::Shared)?;
        let sg = self.handle(Role::Sg)?;
        let dm_h = self.bind(Role::Dm, dm, t * SELECTED * N * F32, false)?;
        let bo_h = self.bind(Role::Bo, bo, t * N * F32, false)?;
        let private = self.batch.slots.as_mut().ok_or(Error::ContextPoisoned)?;
        let slot_h = private.handle.ok_or(Error::ContextPoisoned)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(slot.len() * F32)
            .map_err(|_| Error::HostAllocation)?;
        bytes.extend(slot.iter().flat_map(|v| v.to_le_bytes()));
        private.copy_from_range(0, &bytes)?;
        self.bindings.bind(Role::Slot, slot_h, SLOT_BYTES)?;
        self.push_kernel(
            MoeKernel::Combine,
            linear(t * N)?,
            &[
                ffi::KernelArg::Pointer(dm_h),
                ffi::KernelArg::Pointer(slot_h),
                ffi::KernelArg::Pointer(w),
                ffi::KernelArg::Pointer(shared),
                ffi::KernelArg::Pointer(sg),
                ffi::KernelArg::Pointer(bo_h),
                ffi::KernelArg::I64(t as i64),
            ],
        )?;
        self.scan(MoeBatchStage::Bo, Role::Bo)?;
        self.step = self.step.next();
        Ok(())
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats a later admission error; an
    /// admission error with a clean prefix is the returned error. No route is returned on numerical refusal.
    pub fn finish(mut self) -> Result<MoeBatchCompletion> {
        // `Combine` is optional: a window that ran through the scalar gate is complete.
        // The combine-only program is complete exactly when its single combine step ran, and fetches no route.
        let complete = if self.combine_only {
            self.step == Step::Done
        } else {
            matches!(self.step, Step::Combine | Step::Done) && self.fetch.is_some()
        };
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let fetch = complete && !self.combine_only;
        let drained = self.drain(fetch)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(MoeBatchCompletion {
            refusal: drained.refusal,
            route: if drained.refusal.is_none() {
                drained.route
            } else {
                None
            },
        })
    }

    fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let route_bytes = self.tokens * SELECTED * F32;
        let mut fetched_ids = staging(if write_fetch { route_bytes } else { 0 })?;
        let mut fetched_weights = staging(if write_fetch { route_bytes } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
            // The caller's inputs arrived by synchronous pageable H2D, which may return after host staging only. The
            // program runs on the adapter's dedicated NON-BLOCKING stream, which the legacy default stream does not
            // order against: one real context synchronization separates them.
            let mut operation = context.driver.api.synchronize();
            if operation.is_ok() {
                for command in &mut self.commands {
                    operation = command.launch(context);
                    if operation.is_err() {
                        break;
                    }
                }
            }
            // Every program kernel and GEMM is on the non-blocking stream: the D2H below is only ordered after them
            // by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let (ids, weights) = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(ids, &mut fetched_ids);
                if operation.is_ok() {
                    operation = context.driver.api.copy_to(weights, &mut fetched_weights);
                }
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging owner and every borrowed buffer.
                std::mem::forget((
                    self.commands,
                    self.held,
                    statuses,
                    fetched_ids,
                    fetched_weights,
                ));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain MoE batch drain"));
            }
            combine(combine(operation, sync), pop)?;
        }
        let refusal = match decode_statuses(&statuses, self.checks) {
            Ok(refusal) => refusal,
            Err(error) => {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(error);
            }
        };
        let route = if write_fetch && refusal.is_none() {
            let ids = words::<i32>(&fetched_ids, i32::from_le_bytes)?;
            let weights = words::<f32>(&fetched_weights, f32::from_le_bytes)?;
            // The scans cover the weights; the ids are integers and must be real experts.
            if ids.iter().any(|id| !(0..EXPERTS as i32).contains(id)) {
                self.batch.failed = true;
                self.batch.context.poisoned.set(true);
                return Err(Error::InvalidDriverValue(
                    "MoE route id outside the expert range",
                ));
            }
            Some(MoeRouteBatch { ids, weights })
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            route,
        })
    }
}
struct Drained {
    refusal: Option<MoeBatchStage>,
    deferred: Option<Error>,
    route: Option<MoeRouteBatch>,
}
fn words<T>(bytes: &[u8], decode: fn([u8; 4]) -> T) -> Result<Box<[T]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|_| Error::HostAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| decode(*word)));
    Ok(values.into_boxed_slice())
}
/// The row map must address every one of the `10 * tokens` routed rows exactly once.
fn check_slot_map(slot: &[i32], tokens: usize) -> Result<()> {
    let rows = tokens * SELECTED;
    if slot.len() != rows {
        return Err(Error::InvalidQwenShape);
    }
    let mut seen = [false; SELECTED * MOE_BATCH_MAX_TOKENS];
    for &value in slot {
        let index = usize::try_from(value).map_err(|_| Error::InvalidQwenShape)?;
        if index >= rows || std::mem::replace(&mut seen[index], true) {
            return Err(Error::InvalidQwenShape);
        }
    }
    Ok(())
}
fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl MoePrefillBatch<'_> {
    fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        self.functions = None;
        let mut result = Ok(());
        if let Some(buffer) = self.status.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        if let Some(buffer) = self.slots.take() {
            let release = if self.context.is_poisoned() {
                std::mem::forget(buffer);
                Err(Error::ContextPoisoned)
            } else {
                buffer.release()
            };
            if release.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, release);
        }
        let modules = std::mem::take(&mut self.modules);
        for module in modules.into_iter().flatten() {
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
            result = combine(result, release);
        }
        result
    }
}
impl Drop for MoePrefillBatch<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn stage_slots_follow_program_order_and_sizes_match_roles() {
        for (index, stage) in STAGES.into_iter().enumerate() {
            assert_eq!(stage.slot(), index);
        }
        assert_eq!(MoeBatchStage::Logits.bytes(64), 64 * 512 * 4);
        assert_eq!(MoeBatchStage::RouteWeights.bytes(3), 3 * 10 * 4);
        assert_eq!(MoeBatchStage::ShH.bytes(2), 2 * 640 * 2);
        assert_eq!(MoeBatchStage::MixedH.bytes(2), 2 * 2560 * 2);
        assert_eq!(MoeBatchStage::Sg.bytes(5), 5 * 4);
        assert_eq!(MoeBatchStage::Bo.bytes(2), 2 * 2560 * 4);
        assert!(MoeBatchStage::MixedH.is_half() && MoeBatchStage::ShH.is_half());
        assert!(!MoeBatchStage::Shared.is_half());
        assert_eq!(MOE_BATCH_SCRATCH_BYTES, 3_276_800);
    }

    #[test]
    fn the_combine_only_program_starts_at_the_last_status_slot() {
        // `begin_combine` starts with `checks == Bo.slot()`: the single scanned slot is the last one, every earlier
        // slot stays zero, and a refusal there is attributed to `Bo`.
        assert_eq!(MoeBatchStage::Bo.slot(), SLOTS - 1);
        let mut statuses = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&statuses), SLOTS).unwrap(), None);
        statuses[MoeBatchStage::Bo.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&statuses), SLOTS).unwrap(),
            Some(MoeBatchStage::Bo)
        );
        // A stray bit in a slot the combine-only program never scans would also be 1 and so reported as that
        // stage; the zero kernel clears every slot first, so this cannot happen without a driver fault.
        statuses[MoeBatchStage::Bo.slot()] = 0;
        statuses[MoeBatchStage::Sg.slot()] = 2;
        assert!(decode_statuses(&bytes(&statuses), SLOTS).is_err());
    }

    #[test]
    fn program_has_one_fixed_order_and_combine_is_the_only_tail() {
        let mut step = Step::Images;
        let mut seen = Vec::new();
        while step != Step::Done {
            seen.push(step);
            step = step.next();
        }
        assert_eq!(
            seen,
            [
                Step::Images,
                Step::Router,
                Step::Gate,
                Step::Up,
                Step::Swiglu,
                Step::Down,
                Step::Scalar,
                Step::Combine
            ]
        );
        assert_eq!(Step::Done.next(), Step::Done);
    }

    #[test]
    fn earliest_status_in_program_order_is_the_refusal() {
        let mut words = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap(), None);
        words[MoeBatchStage::Shared.slot()] = 1;
        words[MoeBatchStage::Bo.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&words), SLOTS).unwrap(),
            Some(MoeBatchStage::Shared)
        );
        words[MoeBatchStage::Logits.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&words), SLOTS).unwrap(),
            Some(MoeBatchStage::Logits)
        );
    }

    #[test]
    fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
        let mut words = [0u32; SLOTS];
        words[MoeBatchStage::Sg.slot()] = 1;
        assert!(matches!(
            decode_statuses(&bytes(&words), MoeBatchStage::Sg.slot()),
            Err(Error::InvalidDriverValue(_))
        ));
        words[MoeBatchStage::Sg.slot()] = 2;
        assert!(matches!(
            decode_statuses(&bytes(&words), SLOTS),
            Err(Error::InvalidDriverValue(_))
        ));
        assert!(matches!(
            decode_statuses(&bytes(&words)[..STATUS_BYTES - 4], SLOTS),
            Err(Error::InvalidQwenShape)
        ));
        assert!(matches!(
            decode_statuses(&bytes(&[0; SLOTS]), SLOTS + 1),
            Err(Error::InvalidQwenShape)
        ));
    }

    #[test]
    fn kernel_table_is_closed_and_dequantizers_are_indexed_by_format() {
        for (index, kernel) in MOE_KERNELS.into_iter().enumerate() {
            assert_eq!(kernel.index(), index);
        }
        let mut entries: Vec<_> = MOE_KERNELS
            .into_iter()
            .map(|k| k.entry().to_owned())
            .collect();
        entries.sort();
        entries.dedup();
        assert_eq!(entries.len(), MOE_KERNELS.len());
        let formats = [
            GdnNativeFormat::Q8_0,
            GdnNativeFormat::Q4K,
            GdnNativeFormat::Q5K,
            GdnNativeFormat::Q6K,
            GdnNativeFormat::Iq4Nl,
            GdnNativeFormat::Iq4Xs,
        ];
        for (index, format) in formats.into_iter().enumerate() {
            assert_eq!(format_index(format), index);
        }
        // The shared expert's real matrices: gate / up 640 x 2560, down 2560 x 640.
        assert_eq!(GdnNativeFormat::Q4K.matrix_bytes(FF, N).unwrap(), 921_600);
        assert_eq!(GdnNativeFormat::Q5K.matrix_bytes(FF, N).unwrap(), 1_126_400);
        assert_eq!(GdnNativeFormat::Q6K.matrix_bytes(FF, N).unwrap(), 1_344_000);
        assert_eq!(GdnNativeFormat::Iq4Xs.matrix_bytes(FF, N).unwrap(), 870_400);
        assert_eq!(
            GdnNativeFormat::Q8_0.matrix_bytes(N, FF).unwrap(),
            1_740_800
        );
        assert_eq!(GdnNativeFormat::Iq4Nl.matrix_bytes(N, FF).unwrap(), 921_600);
    }

    #[test]
    fn combine_row_map_must_be_a_permutation_of_the_routed_rows() {
        let identity: Vec<i32> = (0..30).collect();
        assert!(check_slot_map(&identity, 3).is_ok());
        let mut reversed = identity.clone();
        reversed.reverse();
        assert!(check_slot_map(&reversed, 3).is_ok());
        let mut duplicate = identity.clone();
        duplicate[5] = 4;
        let mut high = identity.clone();
        high[0] = 30;
        let mut negative = identity.clone();
        negative[0] = -1;
        for bad in [duplicate, high, negative, identity[..29].to_vec()] {
            assert!(matches!(
                check_slot_map(&bad, 3),
                Err(Error::InvalidQwenShape)
            ));
        }
        assert_eq!(SLOT_BYTES, 2560);
    }

    #[test]
    fn route_launch_covers_eight_tokens_per_block() {
        for (tokens, blocks) in [(1usize, 1u32), (8, 1), (9, 2), (64, 8)] {
            assert_eq!(tokens.div_ceil(8) as u32, blocks);
        }
        assert_eq!(linear(1).unwrap(), ([1, 1, 1], [256, 1, 1]));
        assert_eq!(linear(257).unwrap().0, [2, 1, 1]);
    }

    #[test]
    fn bindings_refuse_overlap_and_rebinding_to_a_different_range() {
        let a = ffi::BufferHandle::synthetic(0x1000);
        let b = ffi::BufferHandle::synthetic(0x2000);
        let overlapping = ffi::BufferHandle::synthetic(0x1800);
        let mut bindings = Bindings::new();
        bindings.bind(Role::Logits, a, 0x1000).unwrap();
        bindings.bind(Role::Ids, b, 0x1000).unwrap();
        bindings.bind(Role::Logits, a, 0x1000).unwrap();
        assert!(matches!(
            bindings.bind(Role::Logits, b, 0x1000),
            Err(Error::InvalidQwenShape)
        ));
        assert!(matches!(
            bindings.bind(Role::Weights, overlapping, 0x100),
            Err(Error::OutputAliasesInput)
        ));
        assert!(bindings.get(Role::Weights).is_err());
        assert!(bindings.get(Role::Ids).unwrap() == (b, 0x1000));
    }

    #[test]
    fn unpinned_artifact_fails_closed_and_pins_check_length_and_digest() {
        static GOOD: &[u8] = b".version 8.0\n\0";
        assert!(matches!(
            pinned(GOOD, 0, [0; 32]),
            Err(Error::InvalidDriverValue(_))
        ));
        let digest = crate::qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]);
        assert!(pinned(GOOD, GOOD.len() - 1, digest).is_ok());
        assert!(pinned(GOOD, GOOD.len() - 2, digest).is_err());
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(pinned(GOOD, GOOD.len() - 1, wrong).is_err());
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "moe_prefill_batch_gpu.rs"]
mod gpu;
