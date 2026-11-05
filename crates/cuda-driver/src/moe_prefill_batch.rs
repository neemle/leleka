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

#[path = "moe_prefill_batch/pinned_fn.rs"]
mod pinned_fn;
#[allow(unused_imports)]
use pinned_fn::pinned;
#[allow(unused_imports)]
pub(crate) use pinned_fn::prefill_asset;
#[allow(unused_imports)]
use pinned_fn::format_index;
#[allow(unused_imports)]
use pinned_fn::linear;
#[allow(unused_imports)]
use pinned_fn::decode_statuses;
#[path = "moe_prefill_batch/impl_moeprefillbatch.rs"]
mod impl_moeprefillbatch;
#[path = "moe_prefill_batch/impl_moebatchprefix.rs"]
mod impl_moebatchprefix;
#[path = "moe_prefill_batch/words_fn.rs"]
mod words_fn;
#[allow(unused_imports)]
use words_fn::words;
#[allow(unused_imports)]
use words_fn::check_slot_map;
#[allow(unused_imports)]
use words_fn::staging;
