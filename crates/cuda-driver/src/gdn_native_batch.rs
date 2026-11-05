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

// ------------------------------------------------------------------ GEMM seam
/// A raw `CUstream` of the context, minted only inside the driver crate (by the
/// closed adapter that owns the stream). It is deliberately not constructible
/// from the runtime crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnStream(usize);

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

// ------------------------------------------------------------------ owner
struct Functions {
    all: [ffi::FunctionHandle; KERNELS.len()],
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
struct Drained {
    refusal: Option<GdnBatchStage>,
    deferred: Option<Error>,
    next_history: Option<Box<[f32]>>,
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

#[path = "gdn_native_batch/pinned_fn.rs"]
mod pinned_fn;
#[allow(unused_imports)]
use pinned_fn::pinned;
#[allow(unused_imports)]
pub(crate) use pinned_fn::prefill_asset;
#[allow(unused_imports)]
pub(crate) use pinned_fn::dequant_asset;
#[allow(unused_imports)]
use pinned_fn::linear;
#[allow(unused_imports)]
use pinned_fn::decode_statuses;
#[path = "gdn_native_batch/impl_context.rs"]
mod impl_context;
#[path = "gdn_native_batch/impl_gdnbatchprefix.rs"]
mod impl_gdnbatchprefix;
#[path = "gdn_native_batch/staging_fn.rs"]
mod staging_fn;
#[allow(unused_imports)]
use staging_fn::staging;
