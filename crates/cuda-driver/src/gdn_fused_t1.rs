//! Closed single-token (T1) fused GDN program of the Original Strata engine (STRA-169).
//!
//! Original default (`no_fused_gdn = false`, program/generate.cpp, core/layer.cpp 250/291/313/325) replaces the
//! decomposed conv / L2 / alpha-beta / gate / step / out-norm launches by
//!   `fused_gdn_conv_l2` (4-tap causal conv + SiLU + both L2 norms, history updated in place),
//!   `fused_gdn_ab`     (BF16 alpha/beta GEMV + softplus/sigmoid epilogues),
//!   `fused_gdn_step_norm` (state update, readout, per-head RMS norm, ssm_norm weight, sigmoid(z) gate; state in
//!   place).
//! The kernels are the verbatim text of `engine/strata/src/kernels/cuda/fused_gdn.cu` (see
//! `offline_gdn_fused_t1_kernel.cu`). The pinned decode/T1 asset of `offline_gdn_kernel.cu` (decomposed
//! `native_gdn = true / fused_gdn = false`) is NOT touched and keeps serving the decomposed path and MTP
//! verification.
//!
//! The Original updates `history` and `state` in place; here the prior stays immutable (the caller seeds a separate
//! candidate owner with the prior bytes: an upload of the canonical host prior, or the bit-exact device copy of the
//! resident mirror performed inside this program) and the candidate is updated in place.
//!
//! Safety shape (same as `moe_prefill_batch.rs` / `gdn_native_batch.rs`): caller-owned exact buffers with
//! pairwise-disjoint roles, one complete finite scan per stage into one status word (earliest stage wins), ONE drain on
//! the context's default stream with a context synchronization before the first launch and before any D2H,
//! completion uncertainty poisons the context and leaks the owners. The candidate state/history reach the host only
//! after a clean complete drain.
use super::gdn_native_batch::GdnStream;
use super::{Context, DeviceBuffer, Error, Result, combine, ffi};

const C: usize = 10_240;
const HV: usize = 48;
const S: usize = 128;
const VALUES: usize = HV * S; // 6144
const HISTORY_WORDS: usize = C * 3;
const STATE_WORDS: usize = S * HV * S; // 786_432
const N_EMBD: usize = 2560;
const SLOTS: usize = 10;
const RESERVE: usize = 128 * 1024 * 1024;
const STATUS_BYTES: usize = SLOTS * 4;
const F32: usize = 4;
const F16: usize = 2;

/// Bytes of the candidate / resident recurrent state.
pub const GDN_FUSED_T1_STATE_BYTES: usize = STATE_WORDS * F32;
/// Persistent device bytes of the owner (its status words).
pub const GDN_FUSED_T1_PERSISTENT_BYTES: usize = STATUS_BYTES;

// ------------------------------------------------------------------ asset
// A privately pinned, candidate-only PTX image produced offline by the toolchain owner from
// `offline_gdn_fused_t1_kernel.cu`:  nvcc -ptx -O3 -arch=sm_120 offline_gdn_fused_t1_kernel.cu -o
// offline_gdn_fused_t1.ptx It does not join the production `Operation` table. Until the pins below are filled in,
// `fused_asset()` refuses (fail closed); no digest is invented here.

// TODO-ROOT: exact byte length (without the trailing NUL) of offline_gdn_fused_t1.ptx.
const FUSED_PTX_LEN: usize = 51663;
// TODO-ROOT: sha256 of offline_gdn_fused_t1.ptx (without the trailing NUL).
const FUSED_PTX_SHA256: [u8; 32] = [
    123, 208, 9, 9, 39, 60, 65, 6, 85, 195, 225, 120, 30, 88, 210, 26, 225, 84, 24, 31, 189, 116, 198, 178, 17, 85,
    116, 140, 151, 3, 93, 211,
];

// ------------------------------------------------------------------ kernel table
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FusedKernel {
    Zero,
    FiniteF32,
    CopyF32,
    ConvL2,
    Ab,
    StepNorm,
    ReplayState,
}
const FUSED_KERNELS: [FusedKernel; 7] = [
    FusedKernel::Zero,
    FusedKernel::FiniteF32,
    FusedKernel::CopyF32,
    FusedKernel::ConvL2,
    FusedKernel::Ab,
    FusedKernel::StepNorm,
    FusedKernel::ReplayState,
];

// ------------------------------------------------------------------ stages
/// Full-buffer finite stages, in the fixed program order. A status slot is the position of the stage, so the
/// earliest set slot is the earliest refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnFusedStage {
    /// The projected QKV `[10240]` (input of the program).
    Qkv,
    /// The projected Z `[6144]` (input of the program).
    Z,
    /// The updated history `[10240][3]`.
    NextHistory,
    /// The conv / SiLU / L2 output `[10240]` (q | k | v).
    H,
    /// Original completed raw alpha accumulators, classified before their epilogue.
    RawAlpha,
    /// Original completed raw beta accumulators, classified before sigmoid can mask infinity.
    RawBeta,
    /// `softplus(alpha + dt) * ssm_a`, `[48]`.
    Gate,
    /// `sigmoid(beta)`, `[48]`.
    Beta,
    /// The normalized, gated readout `[6144]`.
    Y,
    /// The updated recurrent state `[128][48][128]`.
    State,
}
const STAGES: [GdnFusedStage; SLOTS] = [
    GdnFusedStage::Qkv,
    GdnFusedStage::Z,
    GdnFusedStage::NextHistory,
    GdnFusedStage::H,
    GdnFusedStage::RawAlpha,
    GdnFusedStage::RawBeta,
    GdnFusedStage::Gate,
    GdnFusedStage::Beta,
    GdnFusedStage::Y,
    GdnFusedStage::State,
];

/// The fixed program order. `ready` admits exactly the next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Inputs,
    Seed,
    Conv,
    Ab,
    Norm,
    Fetch,
    Done,
}

// ------------------------------------------------------------------ bindings
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Qkv,
    Z,
    Resident,
    NextState,
    NextHistory,
    ConvW,
    H,
    Mixed,
    WAlpha,
    WBeta,
    Dt,
    A,
    Gate,
    Beta,
    Gamma,
    Y,
}
const ROLES: usize = Role::Y as usize + 1;
#[derive(Clone, Copy)]
struct Bindings {
    slots: [Option<(ffi::BufferHandle, usize)>; ROLES],
}

// ------------------------------------------------------------------ owner
/// Persistent owner of the status allocation, the pinned module and every kernel handle. Create and charge it
/// with the other batched owners, before lazy cache growth.
pub struct GdnFusedT1<'ctx> {
    context: &'ctx Context<'ctx>,
    status: Option<DeviceBuffer<'ctx>>,
    module: Option<ffi::ModuleHandle>,
    functions: Option<[ffi::FunctionHandle; FUSED_KERNELS.len()]>,
    failed: bool,
}

// ------------------------------------------------------------------ commands
struct Command {
    function: ffi::FunctionHandle,
    grid: [u32; 3],
    block: [u32; 3],
    args: ffi::GdnPrefillArguments,
}

// ------------------------------------------------------------------ prefix
/// Fixed ordered prefix. No command is launched by construction or appending; the whole prefix runs at `finish`.
pub struct GdnFusedPrefix<'lease, 'ctx> {
    batch: &'lease mut GdnFusedT1<'ctx>,
    held: Vec<&'lease DeviceBuffer<'lease>>,
    commands: Vec<Command>,
    step: Step,
    checks: usize,
    refusal: Option<Error>,
    bindings: Bindings,
    fetch: Option<(ffi::BufferHandle, ffi::BufferHandle)>,
}

/// The seven operands of `fused_gdn_ab`: the activation, the two BF16 matrices, `dt`, `ssm_a`, and the gate and beta
/// outputs.
#[derive(Clone, Copy)]
pub struct GdnAbBuffers<'lease> {
    pub mixed: &'lease DeviceBuffer<'lease>,
    pub w_alpha: &'lease DeviceBuffer<'lease>,
    pub w_beta: &'lease DeviceBuffer<'lease>,
    pub dt: &'lease DeviceBuffer<'lease>,
    pub ssm_a: &'lease DeviceBuffer<'lease>,
    pub gate: &'lease DeviceBuffer<'lease>,
    pub beta: &'lease DeviceBuffer<'lease>,
}

/// The seven completed journal operands of the replay: state, Q/K, H, gate, beta, next state and readout.
#[derive(Clone, Copy)]
pub struct GdnReplayBuffers<'a> {
    pub state: &'a DeviceBuffer<'a>,
    pub qk: &'a DeviceBuffer<'a>,
    pub h: &'a DeviceBuffer<'a>,
    pub gate: &'a DeviceBuffer<'a>,
    pub beta: &'a DeviceBuffer<'a>,
    pub next: &'a DeviceBuffer<'a>,
    pub readout: &'a DeviceBuffer<'a>,
}

/// Completed drain. A numerical refusal withholds the candidate state and history.
pub struct GdnFusedCompletion {
    refusal: Option<GdnFusedStage>,
    fetched: Option<(Box<[f32]>, Box<[f32]>)>,
}
struct Drained {
    refusal: Option<GdnFusedStage>,
    deferred: Option<Error>,
    fetched: Option<(Box<[f32]>, Box<[f32]>)>,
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
        assert_eq!(GdnFusedStage::Qkv.bytes(), 10_240 * 4);
        assert_eq!(GdnFusedStage::Z.bytes(), 6_144 * 4);
        assert_eq!(GdnFusedStage::NextHistory.bytes(), 30_720 * 4);
        assert_eq!(GdnFusedStage::H.bytes(), 10_240 * 4);
        assert_eq!(GdnFusedStage::Gate.bytes(), 48 * 4);
        assert_eq!(GdnFusedStage::Beta.bytes(), 48 * 4);
        assert_eq!(GdnFusedStage::Y.bytes(), 6_144 * 4);
        assert_eq!(GdnFusedStage::State.bytes(), 128 * 48 * 128 * 4);
        assert_eq!(GDN_FUSED_T1_STATE_BYTES, 3_145_728);
        assert_eq!(GDN_FUSED_T1_PERSISTENT_BYTES, 40);
    }

    #[test]
    fn program_has_one_fixed_order() {
        let mut step = Step::Inputs;
        let mut seen = Vec::new();
        while step != Step::Done {
            seen.push(step);
            step = step.next();
        }
        assert_eq!(seen, [Step::Inputs, Step::Seed, Step::Conv, Step::Ab, Step::Norm, Step::Fetch]);
        assert_eq!(Step::Done.next(), Step::Done);
    }

    #[test]
    fn earliest_status_in_program_order_is_the_refusal() {
        let mut statuses = [0u32; SLOTS];
        assert_eq!(decode_statuses(&bytes(&statuses), SLOTS).unwrap(), None);
        statuses[GdnFusedStage::Gate.slot()] = 1;
        statuses[GdnFusedStage::State.slot()] = 1;
        assert_eq!(decode_statuses(&bytes(&statuses), SLOTS).unwrap(), Some(GdnFusedStage::Gate));
        statuses[GdnFusedStage::Qkv.slot()] = 1;
        assert_eq!(decode_statuses(&bytes(&statuses), SLOTS).unwrap(), Some(GdnFusedStage::Qkv));
    }

    #[test]
    fn unused_slots_and_non_boolean_words_are_driver_witness_errors() {
        let mut statuses = [0u32; SLOTS];
        statuses[GdnFusedStage::Y.slot()] = 1;
        // only the first six stages were admitted: a set unused slot is a driver fault, not a refusal.
        assert!(decode_statuses(&bytes(&statuses), 6).is_err());
        statuses = [0; SLOTS];
        statuses[0] = 2;
        assert!(decode_statuses(&bytes(&statuses), SLOTS).is_err());
        assert!(decode_statuses(&bytes(&statuses)[..STATUS_BYTES - 4], SLOTS).is_err());
    }

    #[test]
    fn kernel_table_is_closed_and_geometry_matches_the_original_launches() {
        for (index, kernel) in FUSED_KERNELS.into_iter().enumerate() {
            assert_eq!(kernel.index(), index);
            assert!(kernel.entry().to_str().unwrap().starts_with("leleka_gdn_fused_"));
        }
        // fused_gdn_conv_l2: channels / S blocks of S; fused_gdn_ab: (2 h_v + 7) / 8 blocks of 256;
        // fused_gdn_step_norm: h_v blocks of (S, RG).
        assert_eq!(C / S, 80);
        assert_eq!((2 * HV + 7) / 8, 12);
        assert_eq!(HV, 48);
        // The closed ABI carries at most eight scalar parameters per launch (gdn_native_batch_abi::MAX_ARGS = 8):
        // step_norm 8, ab 8 (two private raw-status words), conv_l2 5, finite 3, copy 3, zero 2.
    }

    #[test]
    fn unpinned_artifact_fails_closed_and_pins_check_length_and_digest() {
        static GOOD: &[u8] = b".version 8.0\n\0";
        assert!(matches!(pinned(GOOD, 0, [0; 32]), Err(Error::InvalidDriverValue(_))));
        let digest = crate::qwen_ffi::sha256(&GOOD[..GOOD.len() - 1]);
        assert!(pinned(GOOD, GOOD.len() - 1, digest).is_ok());
        assert!(pinned(GOOD, GOOD.len() - 2, digest).is_err());
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(pinned(GOOD, GOOD.len() - 1, wrong).is_err());
        assert!(pinned(b"// ptx", 6, [1; 32]).is_err());
    }
}

#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_fused_t1_gpu.rs"]
mod gpu;

#[path = "gdn_fused_t1/pinned.rs"]
mod pinned;
#[allow(unused_imports)]
use pinned::decode_statuses;
#[allow(unused_imports)]
pub(crate) use pinned::fused_asset;
#[allow(unused_imports)]
use pinned::linear;
#[allow(unused_imports)]
use pinned::pinned;
#[path = "gdn_fused_t1/gdn_fused_prefix.rs"]
mod gdn_fused_prefix;
#[path = "gdn_fused_t1/gdn_fused_t1_lifecycle.rs"]
mod gdn_fused_t1_lifecycle;
#[path = "gdn_fused_t1/words.rs"]
mod words;
#[allow(unused_imports)]
use words::staging;
#[allow(unused_imports)]
use words::words;
