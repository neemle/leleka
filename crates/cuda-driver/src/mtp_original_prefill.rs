//! Literal prefill.cpp741..886, Q8_0 branch, on the actual borrowed prompt
//! region. Register as a PRIVATE child of mtp_original_int8: ring/host backing
//! never becomes a public address or a fabricated owning DeviceBuffer.
use super::{
    CHUNKS, Context, DeviceBuffer, Error, HOST_OFFSETS, HOST_RUNS, KV_ENTRIES, MTP_ORIGINAL_MAX_CELLS,
    MTP_ORIGINAL_PINNED_HOST_BYTES, MTP_ORIGINAL_WINDOW, MtpInt8OwnerId, MtpInt8Snapshot, MtpOriginalInt8,
    MtpOriginalRingResources, NativeBatchWorkspace, PAGE_BYTES, Page, Pages, Rc, Result, SCRATCH_FLOATS, Snapshot,
    TAIL_ENTRIES, abi, checked, combine, ring_state, zero_bytes,
};
use crate::ffi::BufferHandle;
use crate::original_prefill_arena::OriginalPromptSpan;
use crate::{OriginalDeviceResidual, OriginalPromptRows};
#[allow(unsafe_code)]
#[path = "mtp_original_prefill_ffi.rs"]
mod prefill_abi;
use prefill_abi::{Arg as A, Arguments as Args, Geometry as PrefillGeometry, Module as Mod};
use std::ffi::CStr;
const RESERVE_BYTES: usize = 128 << 20;
const FLAG_WORDS: usize = 24;
const WIDTHS: [usize; 11] = [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128];
const ENTRIES: &[&CStr] = &[
    c"mtp_prefill_rms",
    c"mtp_prefill_gr_norm",
    c"mtp_prefill_gr_silu",
    c"mtp_prefill_gr_mix",
    c"mtp_prefill_broadcast",
    c"mtp_prefill_embedding",
    c"mtp_prefill_rope",
    c"mtp_prefill_append",
    c"mtp_prefill_finite",
    c"mtp_prefill_iota",
    c"mtp_prefill_encoded",
    c"mtp_prefill_zero",
    c"mtp_prefill_gr_norm_scan",
    c"mtp_prefill_gr_silu_scan",
    c"mtp_prefill_bf16_scan",
    c"mtp_prefill_gr_product_scan",
    c"mtp_prefill_q8_scan",
];
#[path = "mtp_original_prefill_symbols.rs"]
mod symbols;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKvFallback {
    Disabled,
    Empty,
    UnsupportedStorage,
    MissingWeights,
    UnsupportedEmbedding,
    AlternateF16,
    RegionTooSmall,
    NoQ8Tile,
    UnsupportedRopeTable,
}
pub enum DraftKvOutcome {
    Fallback(DraftKvFallback),
    Skipped,
    Cancelled,
    Completed(CompletedDraftKv),
}
/// Actual completed range, not a readiness bit or a scalar committed product.
/// Root retains the lower materialized bound with its real draft window state.
pub struct CompletedDraftKv {
    snapshot: MtpInt8Snapshot,
    first_materialized: usize,
    end: usize,
    generation: u64,
}
/// These are actual whole matrix loans acquired by Root's binding owner. The
/// private runtime adapter independently checks descriptor/role identity.
pub struct OriginalMtpPrefillWeights<'a, 'ctx> {
    pub embedding_norm: &'a DeviceBuffer<'ctx>,
    pub embedding_fc: &'a DeviceBuffer<'ctx>,
    pub hidden_norm: &'a DeviceBuffer<'ctx>,
    pub hidden_fc: &'a DeviceBuffer<'ctx>,
    pub gr_norm: &'a DeviceBuffer<'ctx>,
    pub gr_down: &'a DeviceBuffer<'ctx>,
    pub gr_up: &'a DeviceBuffer<'ctx>,
    pub key: &'a DeviceBuffer<'ctx>,
    pub value: &'a DeviceBuffer<'ctx>,
    pub key_norm: &'a DeviceBuffer<'ctx>,
}
/// The prompt rows whose draft KV `OriginalMtpPrefill::record` writes: their tokens, the KV cell of the first token and
/// the first row that is still missing (earlier rows are already recorded).
#[derive(Clone, Copy)]
pub struct PrefillRows<'a> {
    pub tokens: &'a [i32],
    pub cell0: usize,
    pub first_needed: usize,
}
/// What the draft KV of those rows is computed from: the prior ring snapshot, the draft policy, the MTP weights and
/// the embedding table.
pub struct DraftKvSources<'a, 'ctx> {
    pub prior: &'a MtpInt8Snapshot,
    pub policy: &'a DraftKvPolicy,
    pub weights: OriginalMtpPrefillWeights<'a, 'ctx>,
    pub embedding: OriginalMtpEmbedding<'a, 'ctx>,
}
/// The batch workspace and the draft ring that one `record` walk mutates, with its cancellation poll.
pub struct RecordRun<'a, 'ctx, C> {
    pub workspace: &'a mut NativeBatchWorkspace<'ctx>,
    pub ring: &'a mut MtpOriginalInt8<'ctx>,
    pub cancelled: &'a mut C,
}
/// Entire real embedding source, never a borrowed raw pointer supplied by the
/// public protocol. Construction is private to authenticated source adapters.
pub struct OriginalMtpEmbedding<'a, 'ctx> {
    table: &'a DeviceBuffer<'ctx>,
    kind: EmbeddingKind,
}
/// The layout of a compressed embedding table: code width, bias, group size, vocabulary and whether offsets follow.
#[derive(Clone, Copy)]
pub struct CompressedEmbedding {
    pub bits: i32,
    pub bias: i32,
    pub group: usize,
    pub vocab: usize,
    pub offsets: bool,
}
enum EmbeddingKind {
    Native { kind: i32, row_bytes: usize, vocab: usize },
    Compressed { bits: i32, bias: i32, group: usize, vocab: usize, codes: usize, scales: usize, offsets: bool },
}
/// Explicit Original optional policy. It cannot assert finite tensors, source
/// provenance, or readiness. Unsupported options produce fallback, never success.
pub struct DraftKvPolicy {
    pub disabled: bool,
    pub alternate_f16: bool,
    pub rotated: bool,
    pub q4: bool,
    pub hybrid: bool,
    pub mode: i32,
    pub theta_scale: f32,
    pub freq_scale: f32,
    pub corr_low: f32,
    pub corr_high: f32,
    pub ext_factor: f32,
    pub mscale: f32,
    pub rope_table_enabled: bool,
    pub multimodal_positions: bool,
}
enum Cmd {
    Kernel { asset: usize, index: usize, grid: [u32; 3], block: [u32; 3], shared: u32, args: Args },
    Copy { dst: u64, src: u64, bytes: usize },
    Gemm { x: BufferHandle, w: BufferHandle, y: BufferHandle, rows: i32, n: i32, k: i32, alpha: f32, beta: f32 },
}
struct Region {
    base: BufferHandle,
    bytes: usize,
    b: usize,
    roles: [(usize, usize); 20],
}
pub struct OriginalMtpPrefill<'ctx> {
    context: &'ctx Context<'ctx>,
    modules: [Option<Mod>; 5],
    status: Option<DeviceBuffer<'ctx>>,
    tmp: Option<DeviceBuffer<'ctx>>,
    sms: usize,
    shared_limit: u32,
    failed: bool,
}

#[path = "mtp_original_scalar_prefill.rs"]
mod scalar;
pub(crate) use scalar::session_assets_sealed;
pub use scalar::{
    CompletedOriginalMtpDraft, OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpGrVariant, OriginalMtpRetainedFullWeights,
    OriginalMtpRetainedPrefix, OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill,
    OriginalMtpStepOutput, ScalarDraftKvSources,
};

#[path = "mtp_original_prefill/completed_draft_kv.rs"]
mod completed_draft_kv;
#[allow(unused_imports)]
use completed_draft_kv::aligned;
#[allow(unused_imports)]
use completed_draft_kv::fastdiv;
#[allow(unused_imports)]
use completed_draft_kv::q8_bytes;
#[path = "mtp_original_prefill/original_mtp_prefill.rs"]
mod original_mtp_prefill;
#[path = "mtp_original_prefill/original_mtp_prefill_drop.rs"]
mod original_mtp_prefill_drop;
#[path = "mtp_original_prefill/region.rs"]
mod region;
