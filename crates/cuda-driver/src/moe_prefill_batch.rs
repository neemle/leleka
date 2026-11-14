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
use super::gdn_native_batch::{GdnGemm, GdnNativeFormat, GdnStream, GemmShape, Kernel as DequantKernel};
use super::{Context, DeviceBuffer, Error, Result, combine, ffi};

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
    7, 94, 244, 56, 205, 182, 33, 21, 5, 70, 219, 239, 248, 245, 230, 253, 196, 170, 235, 194, 231, 250, 16, 153, 230,
    204, 110, 255, 63, 91, 111, 52,
];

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
/// The six pinned dequantizers, indexed by [`format_index`].
const DEQUANTS: [DequantKernel; 6] = [
    DequantKernel::DequantQ8_0,
    DequantKernel::DequantQ4K,
    DequantKernel::DequantQ5K,
    DequantKernel::DequantQ6K,
    DequantKernel::DequantIq4Nl,
    DequantKernel::DequantIq4Xs,
];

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
struct Drained {
    refusal: Option<MoeBatchStage>,
    deferred: Option<Error>,
    route: Option<MoeRouteBatch>,
}

#[cfg(test)]
#[path = "moe_prefill_batch/tests.rs"]
mod tests;

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_prefill_batch_gpu.rs"]
mod gpu;

#[path = "moe_prefill_batch/pinned.rs"]
mod pinned;
#[allow(unused_imports)]
use pinned::decode_statuses;
#[allow(unused_imports)]
use pinned::format_index;
#[allow(unused_imports)]
use pinned::linear;
#[allow(unused_imports)]
use pinned::pinned;
#[allow(unused_imports)]
pub(crate) use pinned::prefill_asset;
/// The three caller-lent combine inputs: the route weights `[t][10]`, the shared output `[t][2560]` and the scalar
/// gate logits `[t]`, all f32.
#[derive(Clone, Copy)]
pub struct MoeCombineInputs<'lease> {
    pub route_weights: &'lease DeviceBuffer<'lease>,
    pub shared: &'lease DeviceBuffer<'lease>,
    pub sg: &'lease DeviceBuffer<'lease>,
}

#[path = "moe_prefill_batch/moe_batch_prefix.rs"]
mod moe_batch_prefix;
#[path = "moe_prefill_batch/moe_prefill_batch_lifecycle.rs"]
mod moe_prefill_batch_lifecycle;
#[path = "moe_prefill_batch/words.rs"]
mod words;
#[allow(unused_imports)]
use words::check_slot_map;
#[allow(unused_imports)]
use words::staging;
#[allow(unused_imports)]
use words::words;
