//! Closed batched GDN program of the Strata PREFILL path (STRA-169, option B).
//!
//! One layer-chunk of `T` token rows runs the original prompt-path program:
//! images of `mixed` -> native QKV / Z FP16 GEMMs (dequantized GGUF blocks) ->
//! BF16 alpha / beta GEMMs -> `gdn_gates` -> `gdn_conv` (+history) -> `gdn_l2`
//! -> `gdn_rec_cols_pipe` -> `gdn_out_norm` (f32 `y` and half `y16`) -> native
//! Out GEMM from `y16`. The kernels are the verbatim text of
//! `engine/strata/src/prefill/kernels.cu` (see `offline_gdn_prefill_kernel.cu`);
//! the dequantizers are those of `dequant_bf16.cu`; the GEMMs are cuBLAS calls
//! made by a closed adapter behind [`GdnGemm`]. This is NOT the pinned decode
//! T1 arithmetic of `offline_gdn_kernel.cu`, which stays untouched for decode
//! and MTP verification.
//!
//! Safety shape (copied from `gdn_closed_queue.rs` / `MtpInputWorkspace`): the
//! prior state and history are immutable inputs; the final state and history are
//! written to separate owners; every stage output gets a complete finite scan
//! into one status word; the whole ordered prefix runs under ONE drain with
//! earliest-stage refusal; completion uncertainty poisons the context and the
//! launch/staging owners are leaked on purpose. There is no per-row mid-chunk
//! publication: a refusal anywhere discards the whole chunk.
use super::*;

/// Most token rows of one chunk (largest scan stays below the 2^25-word helper limit).
pub const GDN_BATCH_MAX_TOKENS: usize = 2048;
/// The prompt path's epsilon (`EPS` of prefill.cpp), used by `gdn_l2` and `gdn_out_norm`.
pub const GDN_BATCH_EPSILON: f32 = 1e-6;

const N: usize = 2560;
const HV: usize = 48;
const S: usize = 128;
const C: usize = 10_240;
const ZV: usize = HV * S; // 6144
const CONV_TILE: usize = 64;
const HISTORY_WORDS: usize = C * 3;
const STATE_WORDS: usize = S * HV * S;
const SLOTS: usize = 15;
const STATUS_BYTES: usize = SLOTS * 4;
const F32: usize = 4;
const F16: usize = 2;

// ------------------------------------------------------------------ assets
//
// Two privately pinned, candidate-only PTX images produced offline by the
// toolchain owner from the two `.cu` sources in this directory:
//   nvcc -ptx -O3 -arch=sm_120 offline_gdn_prefill_kernel.cu         -o offline_gdn_prefill.ptx
//   nvcc -ptx -O3 -arch=sm_120 offline_native_dequant_f16_kernel.cu  -o offline_native_dequant_f16.ptx
// Neither joins the production `Operation` asset table. Until the pins below
// are filled in, `asset()` refuses (fail closed); no digest is invented here.

// TODO-ROOT: exact byte length (without the trailing NUL) of offline_gdn_prefill.ptx.
const PREFILL_PTX_LEN: usize = 52304;
// TODO-ROOT: sha256 of offline_gdn_prefill.ptx (without the trailing NUL).
const PREFILL_PTX_SHA256: [u8; 32] = [
    92, 195, 160, 40, 93, 185, 131, 206, 190, 158, 53, 250, 194, 213, 62, 87, 50, 104, 175, 129,
    127, 19, 27, 35, 64, 189, 0, 58, 227, 225, 100, 206,
];
// TODO-ROOT: exact byte length (without the trailing NUL) of offline_native_dequant_f16.ptx.
const DEQUANT_PTX_LEN: usize = 58080;
// TODO-ROOT: sha256 of offline_native_dequant_f16.ptx (without the trailing NUL).
const DEQUANT_PTX_SHA256: [u8; 32] = [
    2, 11, 199, 151, 252, 90, 143, 54, 35, 7, 84, 54, 180, 78, 2, 26, 46, 151, 255, 186, 170, 191,
    84, 210, 115, 234, 206, 193, 49, 50, 235, 42,
];

fn pinned(
    ptx: &'static [u8],
    len: usize,
    digest: [u8; 32],
    what: &'static str,
) -> Result<&'static [u8]> {
    if ptx.last() != Some(&0)
        || !ptx[..ptx.len() - 1].is_ascii()
        || ptx[..ptx.len() - 1].contains(&0)
    {
        return Err(Error::InvalidDriverValue(what));
    }
    let body = &ptx[..ptx.len() - 1];
    if len == 0 || digest == [0; 32] {
        return Err(Error::InvalidDriverValue(
            "GDN prefill artifact pin is unset (TODO-ROOT)",
        ));
    }
    if body.len() != len || crate::qwen_ffi::sha256(body) != digest {
        return Err(Error::InvalidDriverValue(what));
    }
    Ok(ptx)
}
pub(crate) fn prefill_asset() -> Result<&'static [u8]> {
    pinned(
        concat!(include_str!("offline_gdn_prefill.ptx"), "\0").as_bytes(),
        PREFILL_PTX_LEN,
        PREFILL_PTX_SHA256,
        "GDN prefill artifact digest",
    )
}
pub(crate) fn dequant_asset() -> Result<&'static [u8]> {
    pinned(
        concat!(include_str!("offline_native_dequant_f16.ptx"), "\0").as_bytes(),
        DEQUANT_PTX_LEN,
        DEQUANT_PTX_SHA256,
        "native dequant artifact digest",
    )
}

// ------------------------------------------------------------------ kernel table
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Zero,
    FiniteF32,
    FiniteF16,
    MixedPack,
    Gates,
    Conv,
    ConvTiled,
    ConvHist,
    L2,
    RecColsPipe,
    OutNorm,
    DequantQ8_0,
    DequantQ4K,
    DequantQ5K,
    DequantQ6K,
    DequantIq4Nl,
    DequantIq4Xs,
}
const KERNELS: [Kernel; 17] = [
    Kernel::Zero,
    Kernel::FiniteF32,
    Kernel::FiniteF16,
    Kernel::MixedPack,
    Kernel::Gates,
    Kernel::Conv,
    Kernel::ConvTiled,
    Kernel::ConvHist,
    Kernel::L2,
    Kernel::RecColsPipe,
    Kernel::OutNorm,
    Kernel::DequantQ8_0,
    Kernel::DequantQ4K,
    Kernel::DequantQ5K,
    Kernel::DequantQ6K,
    Kernel::DequantIq4Nl,
    Kernel::DequantIq4Xs,
];
impl Kernel {
    pub(crate) fn entry(self) -> &'static std::ffi::CStr {
        match self {
            Self::Zero => c"leleka_gdn_prefill_zero",
            Self::FiniteF32 => c"leleka_gdn_prefill_finite_f32",
            Self::FiniteF16 => c"leleka_gdn_prefill_finite_f16",
            Self::MixedPack => c"leleka_gdn_prefill_mixed_pack",
            Self::Gates => c"leleka_gdn_prefill_gates",
            Self::Conv => c"leleka_gdn_prefill_conv",
            Self::ConvTiled => c"leleka_gdn_prefill_conv_tiled",
            Self::ConvHist => c"leleka_gdn_prefill_conv_hist",
            Self::L2 => c"leleka_gdn_prefill_l2",
            Self::RecColsPipe => c"leleka_gdn_prefill_rec_cols_pipe",
            Self::OutNorm => c"leleka_gdn_prefill_out_norm",
            Self::DequantQ8_0 => c"leleka_native_dequant_f16_q8_0",
            Self::DequantQ4K => c"leleka_native_dequant_f16_q4_k",
            Self::DequantQ5K => c"leleka_native_dequant_f16_q5_k",
            Self::DequantQ6K => c"leleka_native_dequant_f16_q6_k",
            Self::DequantIq4Nl => c"leleka_native_dequant_f16_iq4_nl",
            Self::DequantIq4Xs => c"leleka_native_dequant_f16_iq4_xs",
        }
    }
    const fn is_dequant(self) -> bool {
        matches!(
            self,
            Self::DequantQ8_0
                | Self::DequantQ4K
                | Self::DequantQ5K
                | Self::DequantQ6K
                | Self::DequantIq4Nl
                | Self::DequantIq4Xs
        )
    }
    const fn index(self) -> usize {
        self as usize
    }
}

/// 1-D launch of 256-thread blocks covering `n` items (`blocks_for(n)` of the original).
fn linear(n: usize) -> Result<([u32; 3], [u32; 3])> {
    let blocks = u32::try_from(n.div_ceil(256)).map_err(|_| Error::InvalidQwenShape)?;
    Ok(([blocks.max(1), 1, 1], [256, 1, 1]))
}

// ------------------------------------------------------------------ formats
/// GGUF block formats the GDN QKV / Z / Out projections can carry on the
/// prompt path; each is dequantized to FP16 by the original `group32<TYPE>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnNativeFormat {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Nl,
    Iq4Xs,
}
impl GdnNativeFormat {
    /// The `ggml_type` number the original dispatches on.
    pub const fn ggml_type(self) -> u32 {
        match self {
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq4Nl => 20,
            Self::Iq4Xs => 23,
        }
    }
    /// (values per block, bytes per block).
    const fn block(self) -> (usize, usize) {
        match self {
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Iq4Nl => (32, 18),
            Self::Iq4Xs => (256, 136),
        }
    }
    const fn kernel(self) -> Kernel {
        match self {
            Self::Q8_0 => Kernel::DequantQ8_0,
            Self::Q4K => Kernel::DequantQ4K,
            Self::Q5K => Kernel::DequantQ5K,
            Self::Q6K => Kernel::DequantQ6K,
            Self::Iq4Nl => Kernel::DequantIq4Nl,
            Self::Iq4Xs => Kernel::DequantIq4Xs,
        }
    }
    /// Exact byte size of a `rows x cols` row-major matrix of blocks.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> Result<usize> {
        let (elements, bytes) = self.block();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(elements) {
            return Err(Error::InvalidQwenShape);
        }
        (cols / elements)
            .checked_mul(bytes)
            .and_then(|row| row.checked_mul(rows))
            .ok_or(Error::InvalidQwenShape)
    }
}

// ------------------------------------------------------------------ GEMM seam
/// A raw `CUstream` of the context, minted only inside the driver crate (by the
/// closed adapter that owns the stream). It is deliberately not constructible
/// from the runtime crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnStream(usize);
impl GdnStream {
    /// The legacy default (null) stream, for adapters that run on it.
    #[allow(dead_code)] // Used by host-side adapters and tests.
    pub(crate) const fn default_stream() -> Self {
        Self(0)
    }
    /// An adapter-owned stream address; zero means the default stream.
    #[allow(dead_code)] // Minted by the closed vendor-stream adapter.
    pub(crate) const fn from_raw(address: usize) -> Self {
        Self(address)
    }
    pub(crate) const fn address(self) -> usize {
        self.0
    }
}

/// One shape of a GEMM the closed adapter performs on the context's launch
/// (null) stream: `Y[t][y_offset + n] = alpha*sum_k X[t][k] * W[n][k] + beta*Y`
/// with `alpha = 1`, row stride `ldy` (f32 words) of `Y`, `X` row stride `depth`,
/// `W` row-major `[rows][depth]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmShape {
    pub tokens: usize,
    pub rows: usize,
    pub depth: usize,
    pub ldy: usize,
    pub y_offset: usize,
    pub beta: f32,
}

/// The closed cuBLAS adapter. Implementations ENQUEUE only: they must launch on
/// the same (null) stream as this module's kernels, never synchronize, and make
/// no allocation visible to the caller. They run inside the drain, while the
/// context is current. `x`, `w` and `y` are admitted, exactly sized,
/// pairwise-disjoint device buffers of this context; `w` may be longer than
/// `rows * depth` (the dequantization scratch) and then only its prefix is the
/// matrix.
pub trait GdnGemm {
    /// The ONE stream every GEMM of this adapter enqueues on (IQ's dedicated
    /// non-blocking vendor stream). All kernels of the program, including the
    /// status zeroing, the scans and the dequantizers, are launched on exactly
    /// this stream, so the order of the whole prefix is the stream order.
    fn stream(&self) -> GdnStream;
    /// cublasGemmEx(OP_T, OP_N, rows, tokens, depth, 1, W:CUDA_R_16F, X:CUDA_R_16F,
    /// beta, Y:CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT).
    fn f16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()>;
    /// The same with `CUDA_R_16BF` for `x` and `w`.
    fn bf16(
        &self,
        x: &DeviceBuffer<'_>,
        w: &DeviceBuffer<'_>,
        y: &DeviceBuffer<'_>,
        shape: GemmShape,
    ) -> Result<()>;
}

// ------------------------------------------------------------------ stages
/// Full-buffer finite stages, in the fixed program order. A status slot is the
/// position of the stage, so the earliest set slot is the earliest refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnBatchStage {
    /// FP16 image of `mixed` (rounding can overflow where the f32 value is finite).
    MixedH,
    Qkv,
    Z,
    /// Interleaved alpha / raw-beta projection output, `[t][2*48]`.
    Ab,
    Gate,
    Beta,
    /// Convolution + SiLU output.
    ConvH,
    NextHistory,
    /// `h` after the in-place Q/K L2 normalization.
    Qk,
    /// Witness written by the recurrence kernel itself: the prior state and
    /// every register state after every token's update were finite.
    StateSteps,
    NextState,
    /// Un-normalized readout (`oc`).
    Readout,
    /// Normalized, gated output in f32.
    Y,
    /// Its FP16 image, the Out GEMM's activation.
    Y16,
    /// The Out GEMM result (`bo`).
    Bo,
}
const STAGES: [GdnBatchStage; SLOTS] = [
    GdnBatchStage::MixedH,
    GdnBatchStage::Qkv,
    GdnBatchStage::Z,
    GdnBatchStage::Ab,
    GdnBatchStage::Gate,
    GdnBatchStage::Beta,
    GdnBatchStage::ConvH,
    GdnBatchStage::NextHistory,
    GdnBatchStage::Qk,
    GdnBatchStage::StateSteps,
    GdnBatchStage::NextState,
    GdnBatchStage::Readout,
    GdnBatchStage::Y,
    GdnBatchStage::Y16,
    GdnBatchStage::Bo,
];
impl GdnBatchStage {
    const fn slot(self) -> usize {
        self as usize
    }
    /// Number of scanned elements of the whole buffer for `tokens` rows.
    pub const fn elements(self, tokens: usize) -> usize {
        match self {
            Self::MixedH | Self::Bo => tokens * N,
            Self::Qkv | Self::ConvH | Self::Qk => tokens * C,
            Self::Z | Self::Readout | Self::Y | Self::Y16 => tokens * ZV,
            Self::Ab => tokens * 2 * HV,
            Self::Gate | Self::Beta => tokens * HV,
            Self::NextHistory => HISTORY_WORDS,
            Self::NextState => STATE_WORDS,
            // Written by the kernel; never scanned as a buffer.
            Self::StateSteps => 0,
        }
    }
    const fn is_half(self) -> bool {
        matches!(self, Self::MixedH | Self::Y16)
    }
    fn bytes(self, tokens: usize) -> usize {
        self.elements(tokens) * if self.is_half() { F16 } else { F32 }
    }
}

/// Decode the staged status words. Used slots are exactly 0 (finite) or 1
/// (non-finite); unused slots must be zero. Anything else is a driver witness
/// error, never a numerical refusal.
fn decode_statuses(bytes: &[u8], checks: usize) -> Result<Option<GdnBatchStage>> {
    if bytes.len() != STATUS_BYTES || checks > SLOTS {
        return Err(Error::InvalidQwenShape);
    }
    let mut refusal = None;
    for (i, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = u32::from_le_bytes(*word);
        if value & !1 != 0 || (i >= checks && value != 0) {
            return Err(Error::InvalidDriverValue("GDN batch numeric witness"));
        }
        if value != 0 && refusal.is_none() {
            refusal = Some(STAGES[i]);
        }
    }
    Ok(refusal)
}

/// The fixed program order. `ready` admits exactly the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Images,
    Qkv,
    Z,
    Ab,
    Gates,
    Conv,
    L2,
    Recurrence,
    OutNorm,
    Out,
    Done,
}
impl Step {
    const fn next(self) -> Self {
        match self {
            Self::Images => Self::Qkv,
            Self::Qkv => Self::Z,
            Self::Z => Self::Ab,
            Self::Ab => Self::Gates,
            Self::Gates => Self::Conv,
            Self::Conv => Self::L2,
            Self::L2 => Self::Recurrence,
            Self::Recurrence => Self::OutNorm,
            Self::OutNorm => Self::Out,
            Self::Out | Self::Done => Self::Done,
        }
    }
}

// ------------------------------------------------------------------ bindings
/// Every buffer of one program has one role and one allocation; a role bound
/// again must be the very same range, and distinct roles never overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Mixed,
    MixedH,
    MixedBf,
    MixedBfLo,
    QkvW,
    ZW,
    OutW,
    AlphaW,
    BetaW,
    Scratch,
    Qkv,
    Z,
    Ab,
    Dt,
    SsmA,
    Gate,
    Beta,
    History,
    NextHistory,
    ConvW,
    H,
    StateIn,
    StateOut,
    Y,
    Gamma,
    Y16,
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
    all: [ffi::FunctionHandle; KERNELS.len()],
}
impl Functions {
    fn get(&self, kernel: Kernel) -> ffi::FunctionHandle {
        self.all[kernel.index()]
    }
}

/// Persistent owner of the status allocation, both pinned modules and every
/// kernel handle. Create and charge it before lazy cache growth.
pub struct GdnPrefillBatch<'ctx> {
    capacity: usize,
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    modules: [Option<ffi::ModuleHandle>; 2],
    functions: Option<Functions>,
    failed: bool,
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
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        Self::new_capacity(context, GDN_BATCH_MAX_TOKENS)
    }
    fn new_capacity(context: &'ctx Context<'ctx>, capacity: usize) -> Result<Self> {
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
/// Fixed ordered prefix. No command is launched by construction or appending;
/// the whole prefix runs at `finish`, under one synchronization.
pub struct GdnBatchPrefix<'lease, 'ctx> {
    batch: &'lease mut GdnPrefillBatch<'ctx>,
    tokens: usize,
    gemm: &'lease dyn GdnGemm,
    stream: GdnStream,
    held: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command<'lease>>,
    step: Step,
    checks: usize,
    refusal: Option<Error>,
    bindings: Bindings,
    fetch: Option<ffi::BufferHandle>,
}

/// Completed drain. A numerical refusal withholds the canonical next history.
pub struct GdnBatchCompletion {
    refusal: Option<GdnBatchStage>,
    next_history: Option<Box<[f32]>>,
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

impl<'lease, 'ctx> GdnBatchPrefix<'lease, 'ctx> {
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
    fn function(&self, kernel: Kernel) -> Result<ffi::FunctionHandle> {
        Ok(self
            .batch
            .functions
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .get(kernel))
    }
    /// Admit one caller buffer under `role`. `bytes` is the exact size unless
    /// `at_least`, in which case the whole allocation is bound.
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
        kernel: Kernel,
        geometry: ([u32; 3], [u32; 3]),
        args: &[ffi::KernelArg],
    ) -> Result<()> {
        let function = self.function(kernel)?;
        self.commands.push(Command::Kernel {
            function,
            stream: self.stream,
            grid: geometry.0,
            block: geometry.1,
            args: ffi::GdnPrefillArguments::new(args)?,
        });
        Ok(())
    }
    /// Complete finite scan of the whole buffer bound to `role`, into the
    /// stage's own status word. Stages are scanned strictly in program order.
    fn scan(&mut self, stage: GdnBatchStage, role: Role) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let (handle, bytes) = self.bindings.get(role)?;
        let elements = stage.elements(self.tokens);
        if bytes != stage.bytes(self.tokens) {
            return Err(Error::InvalidQwenShape);
        }
        let status =
            self.batch
                .status_handle()?
                .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        let kernel = if stage.is_half() {
            Kernel::FiniteF16
        } else {
            Kernel::FiniteF32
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
    /// The status word of a stage whose witness a kernel writes itself.
    fn witness_word(&mut self, stage: GdnBatchStage) -> Result<ffi::BufferHandle> {
        if self.checks != stage.slot() || stage != GdnBatchStage::StateSteps {
            return Err(Error::InvalidQwenShape);
        }
        let word =
            self.batch
                .status_handle()?
                .checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        self.checks = stage.slot() + 1;
        Ok(word)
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
    /// Original tail of `gr_mix_kernel`: the FP16 image, the BF16 hi image and
    /// (when `mixed_bf_lo` is given) the BF16 lo image of an f32 `mixed`
    /// `[tokens][2560]`, then the FP16 image scan. For a producer that already
    /// delivers the three images use [`Self::images_supplied`].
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
                Kernel::MixedPack,
                linear(t * N)?,
                &[
                    ffi::KernelArg::Pointer(source),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(bf),
                    lo,
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(GdnBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// The three images were produced by the caller's own (original) gr_mix.
    pub fn images_supplied(
        &mut self,
        mixed_h: &'lease DeviceBuffer<'lease>,
        mixed_bf: &'lease DeviceBuffer<'lease>,
        mixed_bf_lo: Option<&'lease DeviceBuffer<'lease>>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Images)?;
            let t = self.tokens;
            self.bind(Role::MixedH, mixed_h, t * N * F16, false)?;
            self.bind(Role::MixedBf, mixed_bf, t * N * F16, false)?;
            if let Some(buffer) = mixed_bf_lo {
                self.bind(Role::MixedBfLo, buffer, t * N * F16, false)?;
            }
            self.scan(GdnBatchStage::MixedH, Role::MixedH)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- projections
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
        // The dequantized weights: one thread per 32-value group, 256 per block.
        let groups_per_row = depth / 32;
        let groups = rows * groups_per_row;
        self.push_kernel(
            format.kernel(),
            linear(groups)?,
            &[
                ffi::KernelArg::Pointer(blocks),
                ffi::KernelArg::I64((depth / format.block().0 * format.block().1) as i64),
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
    /// Native `attn_qkv` projection: dequantize to FP16, `Y[T,10240] = X . W^T`
    /// with `X` = the FP16 image of `mixed`; then the QKV scan.
    pub fn project_qkv(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        qkv: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Qkv)?;
            let bytes = self.tokens * C * F32;
            self.project_native(
                format,
                (Role::QkvW, weights),
                scratch,
                Role::MixedH,
                (Role::Qkv, qkv),
                C,
                N,
                bytes,
            )?;
            self.scan(GdnBatchStage::Qkv, Role::Qkv)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Native `attn_gate` (Z) projection, `Y[T,6144]`; then the Z scan.
    pub fn project_z(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        z: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Z)?;
            let bytes = self.tokens * ZV * F32;
            self.project_native(
                format,
                (Role::ZW, weights),
                scratch,
                Role::MixedH,
                (Role::Z, z),
                ZV,
                N,
                bytes,
            )?;
            self.scan(GdnBatchStage::Z, Role::Z)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// BF16 `ssm_alpha` then `ssm_beta` into the interleaved `ab` `[T][96]`
    /// (`alpha` at column 0, raw `beta` at column 48), each as the original
    /// does: the hi image with `beta = 0`, then, when the lo image was given,
    /// the lo image accumulated with `beta = 1`. Then the Ab scan.
    pub fn project_alpha_beta(
        &mut self,
        alpha_weights: &'lease DeviceBuffer<'lease>,
        beta_weights: &'lease DeviceBuffer<'lease>,
        ab: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Ab)?;
            let t = self.tokens;
            self.bind(Role::AlphaW, alpha_weights, HV * N * F16, false)?;
            self.bind(Role::BetaW, beta_weights, HV * N * F16, false)?;
            self.bind(Role::Ab, ab, t * 2 * HV * F32, false)?;
            let x = self.buffer_ref(Role::MixedBf)?;
            let lo = self.buffer_ref(Role::MixedBfLo).ok();
            for (weights, y_offset) in [(alpha_weights, 0), (beta_weights, HV)] {
                let shape = |beta| GemmShape {
                    tokens: t,
                    rows: HV,
                    depth: N,
                    ldy: 2 * HV,
                    y_offset,
                    beta,
                };
                self.commands.push(Command::Gemm {
                    gemm: self.gemm,
                    bf16: true,
                    x,
                    w: weights,
                    y: ab,
                    shape: shape(0.0),
                });
                if let Some(lo) = lo {
                    self.commands.push(Command::Gemm {
                        gemm: self.gemm,
                        bf16: true,
                        x: lo,
                        w: weights,
                        y: ab,
                        shape: shape(1.0),
                    });
                }
            }
            self.scan(GdnBatchStage::Ab, Role::Ab)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    // ---------------------------------------------------------------- GDN kernels
    /// `gdn_gates`: `gate` and sigmoid `beta` `[T][48]` from `ab`; two scans.
    pub fn gates(
        &mut self,
        dt: &'lease DeviceBuffer<'lease>,
        ssm_a: &'lease DeviceBuffer<'lease>,
        gate: &'lease DeviceBuffer<'lease>,
        beta: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Gates)?;
            let t = self.tokens;
            let ab = self.handle(Role::Ab)?;
            let dt_h = self.bind(Role::Dt, dt, HV * F32, false)?;
            let a_h = self.bind(Role::SsmA, ssm_a, HV * F32, false)?;
            let gate_h = self.bind(Role::Gate, gate, t * HV * F32, false)?;
            let beta_h = self.bind(Role::Beta, beta, t * HV * F32, false)?;
            self.push_kernel(
                Kernel::Gates,
                linear(t * HV)?,
                &[
                    ffi::KernelArg::Pointer(ab),
                    ffi::KernelArg::Pointer(dt_h),
                    ffi::KernelArg::Pointer(a_h),
                    ffi::KernelArg::Pointer(gate_h),
                    ffi::KernelArg::Pointer(beta_h),
                    ffi::KernelArg::I64(t as i64),
                ],
            )?;
            self.scan(GdnBatchStage::Gate, Role::Gate)?;
            self.scan(GdnBatchStage::Beta, Role::Beta)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_conv`: the 4-tap causal convolution + SiLU over the chunk into `h`
    /// `[T][10240]`, and the history after the chunk into `next_history`
    /// (`history` stays untouched). Chunks of at most 64 rows use the serial
    /// walk, longer ones the tiled kernel plus the history kernel, exactly as
    /// the original launcher selects.
    pub fn conv(
        &mut self,
        history: &'lease DeviceBuffer<'lease>,
        conv_weights: &'lease DeviceBuffer<'lease>,
        next_history: &'lease DeviceBuffer<'lease>,
        h: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Conv)?;
            let t = self.tokens;
            let qkv = self.handle(Role::Qkv)?;
            let hist = self.bind(Role::History, history, HISTORY_WORDS * F32, false)?;
            let w = self.bind(Role::ConvW, conv_weights, C * 4 * F32, false)?;
            let next = self.bind(Role::NextHistory, next_history, HISTORY_WORDS * F32, false)?;
            let h_h = self.bind(Role::H, h, t * C * F32, false)?;
            let t_arg = ffi::KernelArg::I64(t as i64);
            if t <= CONV_TILE {
                self.push_kernel(
                    Kernel::Conv,
                    ([(C / 128) as u32, 1, 1], [128, 1, 1]),
                    &[
                        ffi::KernelArg::Pointer(hist),
                        ffi::KernelArg::Pointer(next),
                        ffi::KernelArg::Pointer(qkv),
                        ffi::KernelArg::Pointer(w),
                        ffi::KernelArg::Pointer(h_h),
                        t_arg,
                    ],
                )?;
            } else {
                self.push_kernel(
                    Kernel::ConvTiled,
                    (
                        [(C / 128) as u32, t.div_ceil(CONV_TILE) as u32, 1],
                        [128, 1, 1],
                    ),
                    &[
                        ffi::KernelArg::Pointer(hist),
                        ffi::KernelArg::Pointer(qkv),
                        ffi::KernelArg::Pointer(w),
                        ffi::KernelArg::Pointer(h_h),
                        t_arg,
                    ],
                )?;
                self.push_kernel(
                    Kernel::ConvHist,
                    ([(C / 128) as u32, 1, 1], [128, 1, 1]),
                    &[
                        ffi::KernelArg::Pointer(next),
                        ffi::KernelArg::Pointer(hist),
                        ffi::KernelArg::Pointer(qkv),
                        t_arg,
                    ],
                )?;
            }
            self.scan(GdnBatchStage::ConvH, Role::H)?;
            self.scan(GdnBatchStage::NextHistory, Role::NextHistory)?;
            self.fetch = Some(next);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_l2`: in-place L2 normalization of the 32 Q/K heads of every row of
    /// `h` (the original's `rsqrtf(ss + eps)` with `eps = 1e-6`); then the scan.
    pub fn l2(&mut self) -> Result<()> {
        let result = (|| {
            self.ready(Step::L2)?;
            let h = self.handle(Role::H)?;
            self.push_kernel(
                Kernel::L2,
                ([32, self.tokens as u32, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::F32(GDN_BATCH_EPSILON),
                ],
            )?;
            self.scan(GdnBatchStage::Qk, Role::H)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_rec_cols_pipe`: the whole-chunk recurrence. `state_in` is the
    /// immutable prior state `[128][48][128]`, `state_out` the separate final
    /// state; `y` receives the un-normalized readout `oc` `[T][6144]`. Then the
    /// per-step state witness (written by the kernel) and then the NextState and
    /// Readout scans (earliest refusal first).
    pub fn recurrence(
        &mut self,
        state_in: &'lease DeviceBuffer<'lease>,
        state_out: &'lease DeviceBuffer<'lease>,
        y: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Recurrence)?;
            let t = self.tokens;
            let h = self.handle(Role::H)?;
            let gate = self.handle(Role::Gate)?;
            let beta = self.handle(Role::Beta)?;
            let s_in = self.bind(Role::StateIn, state_in, STATE_WORDS * F32, false)?;
            let s_out = self.bind(Role::StateOut, state_out, STATE_WORDS * F32, false)?;
            let y_h = self.bind(Role::Y, y, t * ZV * F32, false)?;
            let witness = self.witness_word(GdnBatchStage::StateSteps)?;
            self.push_kernel(
                Kernel::RecColsPipe,
                ([(HV * (S / 32)) as u32, 1, 1], [32, 4, 1]),
                &[
                    ffi::KernelArg::Pointer(s_in),
                    ffi::KernelArg::Pointer(s_out),
                    ffi::KernelArg::Pointer(h),
                    ffi::KernelArg::Pointer(gate),
                    ffi::KernelArg::Pointer(beta),
                    ffi::KernelArg::Pointer(y_h),
                    ffi::KernelArg::I64(t as i64),
                    ffi::KernelArg::Pointer(witness),
                ],
            )?;
            self.scan(GdnBatchStage::NextState, Role::StateOut)?;
            self.scan(GdnBatchStage::Readout, Role::Y)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// `gdn_out_norm`: in place on `y` (f32) plus the half image `y16`
    /// (`hf(v)`), gated by `z`; then the Y and Y16 scans.
    pub fn out_norm(
        &mut self,
        gamma: &'lease DeviceBuffer<'lease>,
        y16: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::OutNorm)?;
            let t = self.tokens;
            let z = self.handle(Role::Z)?;
            let y = self.handle(Role::Y)?;
            let gamma_h = self.bind(Role::Gamma, gamma, S * F32, false)?;
            let y16_h = self.bind(Role::Y16, y16, t * ZV * F16, false)?;
            self.push_kernel(
                Kernel::OutNorm,
                ([t as u32, HV as u32, 1], [128, 1, 1]),
                &[
                    ffi::KernelArg::Pointer(z),
                    ffi::KernelArg::Pointer(gamma_h),
                    ffi::KernelArg::F32(GDN_BATCH_EPSILON),
                    ffi::KernelArg::Pointer(y),
                    ffi::KernelArg::Pointer(y16_h),
                ],
            )?;
            self.scan(GdnBatchStage::Y, Role::Y)?;
            self.scan(GdnBatchStage::Y16, Role::Y16)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Native `ssm_out` projection from the FP16 `y16`: `Y[T,2560] = y16 . W^T`
    /// into `bo`; then the Bo scan.
    pub fn project_out(
        &mut self,
        format: GdnNativeFormat,
        weights: &'lease DeviceBuffer<'lease>,
        scratch: &'lease DeviceBuffer<'lease>,
        bo: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let result = (|| {
            self.ready(Step::Out)?;
            let bytes = self.tokens * N * F32;
            self.project_native(
                format,
                (Role::OutW, weights),
                scratch,
                Role::Y16,
                (Role::Bo, bo),
                N,
                ZV,
                bytes,
            )?;
            self.scan(GdnBatchStage::Bo, Role::Bo)?;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }

    /// Drain the complete admitted prefix once. Earlier numerical refusal beats
    /// a later admission error; an admission error with a clean prefix is the
    /// returned error. No usable history is returned on numerical refusal.
    pub fn finish(mut self) -> Result<GdnBatchCompletion> {
        let complete = self.step == Step::Done && self.fetch.is_some();
        if !complete && self.refusal.is_none() {
            self.refusal = Some(Error::InvalidQwenShape);
        }
        let drained = self.drain(complete)?;
        if drained.refusal.is_none()
            && let Some(error) = drained.deferred
        {
            return Err(error);
        }
        Ok(GdnBatchCompletion {
            refusal: drained.refusal,
            next_history: if drained.refusal.is_none() {
                drained.next_history
            } else {
                None
            },
        })
    }

    fn drain(mut self, fetch: bool) -> Result<Drained> {
        let status = self.batch.status_handle()?;
        let mut statuses = staging(STATUS_BYTES)?;
        let write_fetch = fetch && self.refusal.is_none();
        let mut fetched = staging(if write_fetch { HISTORY_WORDS * F32 } else { 0 })?;
        if self.commands.len() > 1 {
            let context = self.batch.context;
            let guard = context.enter().inspect_err(|_| {
                self.batch.failed = true;
                context.poisoned.set(true);
            })?;
            // The caller's inputs arrived by synchronous pageable H2D, which may
            // return after host staging only. The program runs on the adapter's
            // dedicated NON-BLOCKING stream, which the legacy default stream does
            // not order against: one real context synchronization separates them.
            let mut operation = context.driver.api.synchronize();
            if operation.is_ok() {
                for command in &mut self.commands {
                    operation = command.launch(context);
                    if operation.is_err() {
                        break;
                    }
                }
            }
            // Every program kernel and GEMM is on the non-blocking stream: the
            // D2H below is only ordered after them by this completion fence.
            let sync = context.driver.api.synchronize();
            if operation.is_ok() && sync.is_ok() {
                operation = context.driver.api.copy_to(status, &mut statuses);
            }
            if operation.is_ok() && sync.is_ok() && write_fetch {
                let source = self.fetch.ok_or(Error::InvalidQwenShape)?;
                operation = context.driver.api.copy_to(source, &mut fetched);
            }
            let pop = guard.finish();
            if operation.is_err() || sync.is_err() || pop.is_err() {
                self.batch.failed = true;
                context.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                // Completion is uncertain: retain every actual argument/staging
                // owner and every borrowed buffer; Context poison forbids reuse.
                std::mem::forget((self.commands, self.held, statuses, fetched));
                return combine(combine(operation, sync), pop)
                    .map(|()| unreachable!("uncertain GDN batch drain"));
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
        let next_history = if write_fetch && refusal.is_none() {
            let mut values = Vec::new();
            values
                .try_reserve_exact(HISTORY_WORDS)
                .map_err(|_| Error::HostAllocation)?;
            values.extend(
                fetched
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
            Some(values.into_boxed_slice())
        } else {
            None
        };
        Ok(Drained {
            refusal,
            deferred: self.refusal,
            next_history,
        })
    }
}
struct Drained {
    refusal: Option<GdnBatchStage>,
    deferred: Option<Error>,
    next_history: Option<Box<[f32]>>,
}
fn staging(bytes: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| Error::HostAllocation)?;
    result.resize(bytes, 0);
    Ok(result)
}

impl GdnPrefillBatch<'_> {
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
impl Drop for GdnPrefillBatch<'_> {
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
        assert_eq!(GdnBatchStage::NextState.bytes(7), 3_145_728);
        assert_eq!(GdnBatchStage::NextHistory.bytes(7), 122_880);
        assert_eq!(GdnBatchStage::Qkv.bytes(3), 3 * 40_960);
        assert_eq!(GdnBatchStage::Ab.elements(5), 5 * 96);
        assert_eq!(GdnBatchStage::Y16.bytes(2), 2 * 6144 * 2);
        assert_eq!(GdnBatchStage::MixedH.bytes(2), 2 * 2560 * 2);
        assert_eq!(GdnBatchStage::Bo.bytes(2), 2 * 2560 * 4);
        assert!(GdnBatchStage::MixedH.is_half() && GdnBatchStage::Y16.is_half());
        assert!(!GdnBatchStage::Y.is_half());
    }

    #[test]
    fn program_has_one_fixed_order_and_ends() {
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
                Step::Qkv,
                Step::Z,
                Step::Ab,
                Step::Gates,
                Step::Conv,
                Step::L2,
                Step::Recurrence,
                Step::OutNorm,
                Step::Out
            ]
        );
        assert_eq!(Step::Done.next(), Step::Done);
    }

    #[test]
    fn earliest_status_in_program_order_is_the_refusal() {
        let mut words = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&words), SLOTS).unwrap(), None);
        words[GdnBatchStage::Beta.slot()] = 1;
        words[GdnBatchStage::NextState.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&words), SLOTS).unwrap(),
            Some(GdnBatchStage::Beta)
        );
        words[GdnBatchStage::Qkv.slot()] = 1;
        assert_eq!(
            decode_statuses(&bytes(&words), SLOTS).unwrap(),
            Some(GdnBatchStage::Qkv)
        );
    }

    #[test]
    fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
        let mut words = [0u32; SLOTS];
        words[GdnBatchStage::Y.slot()] = 1;
        assert!(matches!(
            decode_statuses(&bytes(&words), GdnBatchStage::Y.slot()),
            Err(Error::InvalidDriverValue(_))
        ));
        words[GdnBatchStage::Y.slot()] = 2;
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
    fn native_formats_have_the_original_block_geometry() {
        assert_eq!(
            GdnNativeFormat::Q6K.matrix_bytes(10_240, 2_560).unwrap(),
            21_504_000
        );
        assert_eq!(
            GdnNativeFormat::Q8_0.matrix_bytes(2, 64).unwrap(),
            2 * 2 * 34
        );
        assert_eq!(GdnNativeFormat::Iq4Nl.matrix_bytes(1, 32).unwrap(), 18);
        assert_eq!(GdnNativeFormat::Iq4Xs.matrix_bytes(1, 256).unwrap(), 136);
        assert_eq!(GdnNativeFormat::Q4K.matrix_bytes(1, 256).unwrap(), 144);
        assert_eq!(GdnNativeFormat::Q5K.matrix_bytes(1, 256).unwrap(), 176);
        for (rows, cols) in [(0, 256), (1, 0), (1, 255)] {
            assert!(GdnNativeFormat::Q6K.matrix_bytes(rows, cols).is_err());
        }
        let types: Vec<u32> = [
            GdnNativeFormat::Q8_0,
            GdnNativeFormat::Q4K,
            GdnNativeFormat::Q5K,
            GdnNativeFormat::Q6K,
            GdnNativeFormat::Iq4Nl,
            GdnNativeFormat::Iq4Xs,
        ]
        .into_iter()
        .map(GdnNativeFormat::ggml_type)
        .collect();
        assert_eq!(types, [8, 12, 13, 14, 20, 23]);
    }

    #[test]
    fn kernel_table_is_closed_and_indexed_by_position() {
        for (index, kernel) in KERNELS.into_iter().enumerate() {
            assert_eq!(kernel.index(), index);
            assert!(!kernel.entry().to_bytes().is_empty());
        }
        let mut entries: Vec<_> = KERNELS.into_iter().map(|k| k.entry().to_owned()).collect();
        entries.sort();
        entries.dedup();
        assert_eq!(entries.len(), KERNELS.len());
        assert_eq!(KERNELS.into_iter().filter(|k| k.is_dequant()).count(), 6);
    }

    #[test]
    fn linear_launches_cover_every_item_in_256_blocks() {
        assert_eq!(linear(1).unwrap(), ([1, 1, 1], [256, 1, 1]));
        assert_eq!(linear(256).unwrap().0, [1, 1, 1]);
        assert_eq!(linear(257).unwrap().0, [2, 1, 1]);
        assert_eq!(linear(GDN_BATCH_MAX_TOKENS * C).unwrap().0[0], 81_920);
    }

    #[test]
    fn bindings_refuse_overlap_and_rebinding_to_a_different_range() {
        let a = ffi::BufferHandle::synthetic(0x1000);
        let b = ffi::BufferHandle::synthetic(0x2000);
        let overlapping = ffi::BufferHandle::synthetic(0x1800);
        let mut bindings = Bindings::new();
        bindings.bind(Role::Qkv, a, 0x1000).unwrap();
        bindings.bind(Role::Z, b, 0x1000).unwrap();
        bindings.bind(Role::Qkv, a, 0x1000).unwrap();
        assert!(matches!(
            bindings.bind(Role::Qkv, b, 0x1000),
            Err(Error::InvalidQwenShape)
        ));
        assert!(matches!(
            bindings.bind(Role::Qkv, a, 0x800),
            Err(Error::InvalidQwenShape)
        ));
        assert!(matches!(
            bindings.bind(Role::Gate, overlapping, 0x100),
            Err(Error::OutputAliasesInput)
        ));
        assert!(bindings.get(Role::Gate).is_err());
        assert!(bindings.get(Role::Z).unwrap() == (b, 0x1000));
    }

    #[test]
    fn unpinned_artifacts_fail_closed_and_pins_check_length_and_digest() {
        static GOOD: &[u8] = b".version 8.0\n\0";
        assert!(matches!(
            pinned(GOOD, 0, [0; 32], "x"),
            Err(Error::InvalidDriverValue(_))
        ));
        let digest = crate::qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]);
        assert!(pinned(GOOD, GOOD.len() - 1, digest, "x").is_ok());
        assert!(pinned(GOOD, GOOD.len() - 2, digest, "x").is_err());
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(pinned(GOOD, GOOD.len() - 1, wrong, "x").is_err());
        static NO_NUL: &[u8] = b".version 8.0\n";
        assert!(pinned(NO_NUL, NO_NUL.len(), digest, "x").is_err());
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "gdn_native_batch_gpu.rs"]
mod gpu;

// Original physical prompt arena producer: old whole-owner API remains exact.
#[path = "gdn_prompt_device.rs"]
mod prompt_device;
pub use prompt_device::{OriginalGdnPromptDevice, OriginalGdnPromptWeights};
