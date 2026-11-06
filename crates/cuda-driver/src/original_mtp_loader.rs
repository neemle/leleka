//! Load-time port of Original `core/mtp.cpp:80-415` (`MtpDrafter::load`/`bind`).
//!
//! This file is the pure half: checked resource plans, the captured
//! geometry/session/device inputs of `load` (`OriginalMtpCapture`), and the
//! admission of the retained ring against the Original KV-mode plan. It reads
//! no file and touches no CUDA object. Its callers are
//! `original_mtp_rt` (RT directory bytes), `original_mtp_bank` (device banks and
//! the nine-name check), `original_mtp_draft_head` (optional `draft_vocab.bin`
//! head gather) and the runtime assembly that binds those to the genuine
//! `mtp_original_full_*` / session owners.
//!
//! Original dense.bin is a whole-file fread after 64-bit seek/tell. Only
//! experts.bin uses the 64 MiB initialized chunk, then synchronous H2D per chunk;
//! this is not a 64 MiB libc stream-buffer/setvbuf policy.
//!
//! The Rust owners are closed to the shipped profile (256K cells, fixed 32768
//! window, INT8 ring, 512 experts); `OriginalMtpLoadPlan::new` refuses any
//! capture outside it instead of silently planning something the retained
//! owners cannot represent.
//!
//! Trace: imported mtp.cpp SHA256
//! 71d8a93f6edc18916a5df9954cba372833f3cfd4efd952e2aedaed089a8d3fb4;
//! layer.cpp 9f4b15c92a0794872e0c2f86b4b822d4e88707d4c6e0e87dacb1ca9c1010cc5b;
//! sampler.cu 035497c8880a7951641fd9274b42306852fcbcff09fadb40294c9cd6ddfb8b4c.
//! Imported source is not labelled byte-equal to historical attested live code.

pub(crate) const EXPERT_READ_BYTES: u64 = 64 << 20;
pub(crate) const EXPERT_BLOB_BYTES: u64 = 1_382_400;
pub(crate) const COUPLED_HISTORY: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoaderError {
    Geometry,
    Overflow,
    /// `load` step 1: `max_t < 1 || max_t > kVerifyMaxT`.
    MaxTOutOfRange,
    /// A capture value the closed retained owners cannot represent.
    ClosedProfile(&'static str),
    /// The retained ring's actual mode contradicts the Original KV plan.
    RingMode,
}
type PlanResult<T> = std::result::Result<T, LoaderError>;

/// The Original `load`/`bind` actions in source order. Performed by:
/// 1-3 `Context::original_mtp_rt_bank`; 4 its final nine-name check; 5-8 the
/// retained `original_mtp_shared_layout_with_ring` (state, mapped staging,
/// scratch arena, ring mode fallback); 9 its capture stream; 10
/// `Context::original_mtp_draft_head`; 11 the coupled layout +
/// `OriginalMtpActor::adopt`. The list is the audit order, not an executor.
pub(crate) const LOAD_ORDER: &[&str] = &[
    "capture actual current CUDA device/session geometry",
    "dense.txt parse; whole dense.bin read; dense allocation and H2D",
    "experts.bin open; whole device bank allocation; 64MiB read/H2D loop",
    "required nine q8_0 names checked after both banks",
    "temporarily force with-key/nonhybrid draft KV; hybrid becomes INT8",
    "state allocation/init; mapped-host failure may retry fully resident",
    "restore global INT8/hybrid settings; state zero; device synchronize",
    "six separate zeroed mapped staging owners; one aligned scratch arena",
    "identity IDs H2D; nonblocking capture stream creation",
    "bind actual native head; optional subset gather and synchronize",
    "optional coupled resources, inverse map, synchronize, then coupled_ok",
];

/// Destructor order from mtp.cpp:102–128. Unknown-completion retention must be
/// supplied by the Rust driver, rather than pretending a failed drain is done.
pub(crate) const RELEASE_ORDER: &[&str] = &[
    "capture stream synchronize",
    "prefill graph executables",
    "prefill device arena",
    "round/step and coupled graph executables",
    "coupled params/ring/inverse/scratch",
    "coupled mapped params/history",
    "capture stream",
    "dense",
    "experts",
    "KV state arena",
    "scratch arena",
    "head logits/subset head/subset IDs",
    "six mapped token/step/position/row/output/probability owners",
];

/// The scalar/full-forward donor already owns role extents and GPU arithmetic.
/// This ledger covers loader bank bytes, not copies of those retained owners.
#[derive(Debug, Clone, Copy)]
pub struct WeightBankPlan {
    pub dense_file_bytes: u64,
    pub expert_device_bytes: u64,
    pub device_bytes: u64,
    pub dense_host_peak: u64,
    pub expert_host_peak: u64,
}
#[derive(Debug, Clone, Copy)]
pub struct ReadRange {
    pub offset: u64,
    pub bytes: u64,
}
pub struct ExpertReads {
    offset: u64,
    end: u64,
}
pub(crate) const REQUIRED_Q8_NAMES: &[&str] = &[
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];

/// Values must come from actual ModelGeometry/current primary QSA state and the
/// already selected Original startup settings; this plan does not read env vars.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvInputs {
    pub max_cells: u64,
    pub max_t: u64,
    pub requested_window: i64,
    pub resident_cells: u64,
    pub ring_off: bool,
    pub main_off: bool,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub index_dim: u64,
    pub int8: bool,
    pub hybrid: bool,
    pub q4: bool,
    pub int8_rotated: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    Resident,
    Streamed,
    WindowRing,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    F16,
    Int8 { rotated: bool },
    Q4,
}
#[derive(Debug, Clone, Copy)]
pub struct KvPlan {
    pub mode: KvMode,
    pub format: KvFormat,
    pub pages: u64,
    pub slots: u64,
    pub pooled_rows: u64,
    pub effective_window: u64,
    pub attention_capacity: u64,
    pub attention_scratch_floats: u64,
    pub state_device_allocation: u64,
    pub authoritative_host_allocation: u64,
    pub state_mapped_step_bytes: u64,
    pub state_mapped_position_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub enum CoupledPlan {
    Off,
    /// Literal setup_coupled succeeds without enabling it when scratch==0.
    ArgmaxVocabularyTooWide,
    Allocate {
        params: u64,
        ring: u64,
        scratch: u64,
        inverse_map: u64,
        mapped_params: u64,
        mapped_history: u64,
        device_total: u64,
    },
}

/// Original bind_bytes is an upper estimate, deliberately distinct from actual
/// setup allocation. A valid optional draft_vocab file is >=4B and divisible by4;
/// otherwise Original ignores it. Existing actual owners add zero new charge.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BindInputs {
    pub max_t: u64,
    pub vocabulary: u64,
    pub head_row_bytes: u64,
    pub logits_already_owned: bool,
    pub subset_already_owned: bool,
    pub observed_subset_file_bytes: Option<u64>,
    pub coupled_enabled: bool,
    pub coupled_params_already_owned: bool,
}

/// The shipped profile every retained owner is closed to. The first six equal
/// `OriginalSessionGeometry::original()` (asserted in tests on Linux); the last
/// two equal `MTP_ORIGINAL_MAX_CELLS` / `MTP_ORIGINAL_WINDOW`.
pub(crate) const PROFILE_N_EXPERT: u64 = 512;
pub(crate) const PROFILE_TOP_K: u64 = 10;
pub(crate) const PROFILE_HEADS: u64 = 24;
pub(crate) const PROFILE_KV_HEADS: u64 = 2;
pub(crate) const PROFILE_HEAD_DIM: u64 = 256;
pub(crate) const PROFILE_INDEX_DIM: u64 = 128;
pub(crate) const CLOSED_MAX_CELLS: u64 = 262_144;
pub(crate) const CLOSED_WINDOW: i64 = 32_768;
pub(crate) const VOCABULARY_LIMIT: u64 = 262_144;

/// Original startup globals the draft state reads (`qsa_*` settings), resolved
/// once by the operator adapter, never inferred during load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginalMtpKvStartup {
    pub resident_cells: u64,
    pub ring_off: bool,
    pub main_off: bool,
    pub int8: bool,
    pub hybrid: bool,
    pub q4: bool,
    pub int8_rotated: bool,
}

/// Everything `MtpDrafter::load`/`bind` capture from `ModelGeometry`,
/// `SessionState`, the current device and the call arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginalMtpCapture {
    /// `cudaGetDevice` at load: the drafter lives on this device.
    pub device: i32,
    /// `g.n_expert` and `ss.k`.
    pub n_expert: u64,
    pub top_k: u64,
    /// `ss.qsa_states[ss.qsa_primary()].max_cells`.
    pub max_cells: u64,
    pub max_t: u64,
    /// `load(..., window)`; Original default 32768.
    pub window: i64,
    /// `output.weight` `ne1` (checked at bind).
    pub vocabulary: u64,
    pub kv: OriginalMtpKvStartup,
    /// `coupled_draft_env()` preference.
    pub coupled_requested: bool,
}

/// The planned resources of one load. Immutable; admission against the actual
/// ring and the reserve for `bind` are methods so no caller recomputes them.
#[derive(Debug, Clone, Copy)]
pub struct OriginalMtpLoadPlan {
    capture: OriginalMtpCapture,
    kv_inputs: KvInputs,
    bank: WeightBankPlan,
    kv: KvPlan,
    staging: [u64; 6],
}

#[cfg(test)]
mod tests;

mod impl_loadererror;
#[allow(unused_imports)]
use impl_loadererror::add;
#[allow(unused_imports)]
use impl_loadererror::aligned;
#[allow(unused_imports)]
pub(crate) use impl_loadererror::bind_bytes;
#[allow(unused_imports)]
use impl_loadererror::ceil;
#[allow(unused_imports)]
pub(crate) use impl_loadererror::coupled_plan;
#[allow(unused_imports)]
pub(crate) use impl_loadererror::mapped_staging;
#[allow(unused_imports)]
use impl_loadererror::mul;
#[allow(unused_imports)]
pub use impl_loadererror::original_mtp_bind_reserve;
mod impl_originalmtploadplan;
