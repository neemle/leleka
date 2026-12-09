//! Literal tail of MtpDrafter::record_forward(full=true), T==1. Private child
//! of scalar prefill: only that genuine prefix can create its capture input.
//! No public raw span, readiness bit, or host float array authorizes this chain.
#[cfg(test)]
use super::TAIL_ENTRIES;
use super::{
    Arg, Arguments, BufferHandle, CHUNKS, CStr, Context, DeviceBuffer, DraftKvOutcome, DraftKvPolicy, DraftShape,
    EmbeddingKind, Error, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, Module, MtpInt8OwnerId,
    MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalRingResources, OriginalDeviceResidual, OriginalGpuStream,
    OriginalGraphResources, OriginalLayoutSetup, OriginalMtpEmbedding, OriginalMtpGrVariant,
    OriginalMtpRetainedScalarWeights, OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, PAGE_BYTES, PrefillRows,
    ProjectionBuffers, RESERVE_BYTES, Rc, RecordRun, RefCell, Result, SCALAR_FLAGS, SCRATCH_FLOATS, ScalarCommand,
    ScalarDraftKvSources, Scratch, abi, aligned, checked, combine, mapped_records, physical_layout, ring_state,
    role_extents,
};
#[allow(unsafe_code)]
mod full_abi;
use full_abi::{Arg as F, Arguments as FA, Module as FM};
#[allow(unsafe_code)]
mod full_mapped;
mod symbols;
use crate::mtp_dense_kv::original_int8::abi::LaunchShape;
use crate::native_head::OriginalMtpNativeEmbedding;
use crate::native_head::mtp_embedding::OriginalMtpNativeGather;
use crate::{FullForwardHead, NativeHeadDispatch, OriginalCapture, SamplerParams};
use physical_layout::POS_ROW_BYTES;
use std::cell::Cell;
const TAIL_FLAGS: usize = 64;
/// Byte extent of each of the fifteen retained full-layer role owners: query, query norm and output projections, the
/// final GR norm, down, up and injection, the router, the shared expert's gate, up, down and scalar, and the
/// attention hyper-connection's norm, down and up.
fn full_extents(shape: &DraftShape) -> [usize; 15] {
    let (n, hw, lr) = (shape.n, shape.hc_width(), shape.hc_lr);
    let n_blocks = n / 32 * 34;
    let attention_blocks = shape.attention_width() / 32 * 34;
    let shared_blocks = shape.shared_ff / 32 * 34;
    [
        shape.query_rows() * n_blocks,
        4 * shape.head_dim,
        n * attention_blocks,
        4 * hw,
        lr * hw * 2,
        hw * lr * 2,
        8 * hw,
        shape.experts * n * 2,
        shape.shared_ff * n_blocks,
        shape.shared_ff * n_blocks,
        n * shared_blocks,
        2 * n,
        4 * hw,
        lr * hw * 2,
        hw * lr * 2,
    ]
}

/// Retains the actual eleven prefix weights and one genuine embedding owner.
/// Native mapped storage is never represented as a fabricated DeviceBuffer.
pub struct OriginalMtpRetainedPrefix<'ctx> {
    context: &'ctx Context<'ctx>,
    roles: [Rc<DeviceBuffer<'ctx>>; 11],
    embedding: PrefixEmbedding<'ctx>,
}
enum PrefixEmbedding<'ctx> {
    Device { bank: Rc<OriginalMtpRetainedScalarWeights<'ctx>> },
    Native(OriginalMtpNativeEmbedding<'ctx>),
}
/// Fixed actual role order is documented in CONTRACT. This owner retains actual
/// model allocations; geometry admission is not a model or numerical certificate.
pub struct OriginalMtpRetainedFullWeights<'ctx> {
    context: &'ctx Context<'ctx>,
    prefix: Rc<OriginalMtpRetainedPrefix<'ctx>>,
    roles: [Rc<DeviceBuffer<'ctx>>; 15],
    experts: Rc<DeviceBuffer<'ctx>>,
    head: Rc<DeviceBuffer<'ctx>>,
    head_kind: u32,
    vocab: usize,
    id_vocab: usize,
    subset: Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>,
    dispatch: NativeHeadDispatch,
}
/// These settings are actual Original configuration, never input authority.
pub struct OriginalMtpFullPolicy {
    pub native_router: bool,
    pub legacy_router_mode: u8,
    pub native_shared_scalar: bool,
    pub native_combine: bool,
    pub old_grouped_s2: bool,
    pub native_final_gr: bool,
    pub fp32_final_gr: bool,
    pub gr: OriginalMtpGrVariant,
    pub kv: DraftKvPolicy,
    pub coupled_j: Option<u8>,
    /// Enqueue the chain steps of a greedy draft with `min_p` 0 back to back and read them after one stream drain
    /// (`LELEKA_DRAFT_CHAIN_PIPELINE`; the kernels and their order are the sequential path's).
    pub chain_pipeline: bool,
    /// Launch the adjacent finite and Q8_1 scale guards of a step as one batched guard
    /// (`LELEKA_DRAFT_CHECK_MERGE`; the same checks of the same buffers at the same positions, fewer launches).
    pub check_merge: bool,
}
struct TailLayout {
    sizes: [usize; 36],
    offsets: [usize; 36],
    bytes: usize,
}
struct FullOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    /// The widths of the served model's draft layer.
    shape: DraftShape,
    modules: Vec<Rc<FM>>,
    scratch: Option<Rc<DeviceBuffer<'ctx>>>,
    original_layout: Option<physical_layout::Layout>,
    extras: [Option<DeviceBuffer<'ctx>>; 7],
    layout: TailLayout,
    weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
    failed: Cell<bool>,
    mapped: RefCell<Option<full_mapped::MappedOwner>>,
    max_t: usize,
    coupled: bool,
    source: RefCell<Option<full_round::StagedSource<'ctx>>>,
}
/// Graph resources retain this actual owner, ring physical Rc, prefix allocations
/// and whole model weights through any replay/unknown completion.
pub struct OriginalMtpFullForward<'ctx> {
    inner: Rc<FullOwned<'ctx>>,
}
struct FullCommand {
    asset: usize,
    index: usize,
    shape: LaunchShape,
    args: FA,
}
/// The scalar prefix of one draft round: its commands, the optional native embedding capture that runs before the
/// second command, and the row of the step and position tables the round's records live at.
pub(super) struct ScalarPrefixPlan<'ctx> {
    commands: Vec<ScalarCommand>,
    native_embedding: Option<OriginalMtpNativeGather<'ctx>>,
    step_row: usize,
}

/// The rows a scalar prefix covers: how many token rows it embeds and the row of the step and position tables it
/// records at.
#[derive(Clone, Copy)]
struct PrefixRows {
    rows: usize,
    step_row: usize,
}

/// Private exact prefix loan. Only capture_prefix (below) creates it after all
/// current whole-owner/Context/alias admission and actual prefix kernels enqueue.
struct ForwardPrefix<'a, 'ctx> {
    scalar: &'a OriginalMtpScalarPrefill<'ctx>,
    ring: &'a MtpOriginalInt8<'ctx>,
    step: u64,
    pos: u64,
    q: u64,
    r: u64,
    mixed: u64,
    inj: u64,
}

/// Actual capture resources, minted only from the scalar producer's real
/// prepared prefix plan. Generic callers cannot create or replace these owners.
pub struct OriginalMtpForwardProgram<'ctx> {
    context: &'ctx Context<'ctx>,
    owners: PrefixOwners<'ctx>,
    ring: MtpOriginalRingResources<'ctx>,
    tail: Rc<FullOwned<'ctx>>,
    prefix: Vec<ScalarCommand>,
    tail_commands: Vec<FullCommand>,
    args: TailArgs,
    native_embedding: Option<OriginalMtpNativeGather<'ctx>>,
    coupled_stage: Option<FA>,
    addrs: ScalarAddrs,
    /// Captured without the tail flag reset (the prefix plan drops its status reset too): the numerical flags of
    /// a chain step OR into the words the draft round's own resets cleared, so the host reads them once for a run
    /// of steps enqueued back to back.
    accumulate_flags: bool,
    /// The batched guard module, loaded when the policy asks for merged checks.
    check_batch: Option<mtp_original_check_batch_program::CheckBatchModules>,
}

/// The scalar prefix's modules and the buffers its commands run on.
struct PrefixOwners<'ctx> {
    modules: [Rc<Module>; 6],
    scratch: Rc<DeviceBuffer<'ctx>>,
    status: Rc<DeviceBuffer<'ctx>>,
    records: Rc<DeviceBuffer<'ctx>>,
    mapped: Rc<RefCell<Option<mapped_records::MappedOwner>>>,
}

/// Launch arguments of the tail: the q split copy, the step window and the tail flag reset.
struct TailArgs {
    split: Box<full_abi::Copy2D>,
    window: abi::Arguments,
    reset: Arguments,
}

/// Device addresses the selection kernel reads.
struct ScalarAddrs {
    residual_offset: usize,
    input: u64,
    token: u64,
}

/// Actual recorded draft, not target acceptance or canonical state authority.
pub struct OriginalMtpStepOutput {
    pub token: i32,
    pub probability: f32,
}

mod full_drafter;
pub(crate) mod full_round;
pub use full_drafter::{CompletedOriginalMtpDraft, OriginalMtpDrafter};
pub use full_round::OriginalMtpDraftProgram;

mod session_coupling;
pub(crate) use session_coupling::session_assets_sealed;

#[cfg(test)]
mod role_map_tests;

mod context;
mod full_owned;
mod mtp_original_check_batch_program;
mod mtp_original_full_init;
mod original_mtp_full_forward;
mod original_mtp_retained_prefix;
mod validate_scalar_prefix;
use validate_scalar_prefix::chain_mtp_assets;
use validate_scalar_prefix::daily_mtp;
use validate_scalar_prefix::fixed_entry;
use validate_scalar_prefix::mmvf_block;
use validate_scalar_prefix::push;
use validate_scalar_prefix::validate_scalar_prefix;
mod context_original_mtp_shared_layout;
mod full_forward_prefix_program;
mod matrix_vector_planning;
mod original_mtp_forward_program;
mod original_mtp_forward_program_original_graph;
