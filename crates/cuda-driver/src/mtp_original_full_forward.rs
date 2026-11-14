//! Literal tail of MtpDrafter::record_forward(full=true), T==1. Private child
//! of scalar prefill: only that genuine prefix can create its capture input.
//! No public raw span, readiness bit, or host float array authorizes this chain.
use super::{
    Arg, Arguments, BufferHandle, CHUNKS, CStr, Context, DeviceBuffer, DraftKvOutcome, DraftKvPolicy, EmbeddingKind,
    Error, HOST_OFFSETS, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_WINDOW, Module, MtpInt8OwnerId, MtpInt8Snapshot,
    MtpOriginalInt8, MtpOriginalRingResources, OriginalDeviceResidual, OriginalGpuStream, OriginalGraphResources,
    OriginalLayoutSetup, OriginalMtpEmbedding, OriginalMtpGrVariant, OriginalMtpRetainedScalarWeights,
    OriginalMtpScalarPolicy, OriginalMtpScalarPrefill, PAGE_BYTES, PrefillRows, ProjectionBuffers, RESERVE_BYTES, Rc,
    RecordRun, RefCell, Result, SCALAR_FLAGS, SCRATCH_FLOATS, ScalarCommand, ScalarDraftKvSources, Scratch, abi,
    aligned, checked, combine, mapped_records, physical_layout, ring_state,
};
#[cfg(test)]
use super::TAIL_ENTRIES;
#[allow(unsafe_code)]
#[path = "mtp_original_full_ffi.rs"]
mod full_abi;
use full_abi::{Arg as F, Arguments as FA, Module as FM};
#[allow(unsafe_code)]
#[path = "mtp_original_full_mapped.rs"]
mod full_mapped;
#[path = "mtp_original_full_head_dispatch.rs"]
mod head_dispatch;
#[path = "mtp_original_full_symbols.rs"]
mod symbols;
use crate::mtp_dense_kv::original_int8::abi::LaunchShape;
use crate::native_head::OriginalMtpNativeEmbedding;
use crate::native_head::mtp_embedding::OriginalMtpNativeGather;
use crate::{FullForwardHead, NativeHeadDispatch, OriginalCapture, SamplerParams};
use std::cell::Cell;
const TAIL_FLAGS: usize = 64;
const FULL_EXTENTS: [usize; 15] = [
    12288 * 80 * 34,
    1024,
    2560 * 192 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    4 * 10240 * 2,
    512 * 2560 * 2,
    640 * 80 * 34,
    640 * 80 * 34,
    2560 * 20 * 34,
    5120,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
];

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

#[path = "mtp_original_full_drafter.rs"]
mod full_drafter;
#[path = "mtp_original_full_round.rs"]
pub(crate) mod full_round;
pub use full_drafter::{CompletedOriginalMtpDraft, OriginalMtpDrafter};
pub use full_round::OriginalMtpDraftProgram;

#[path = "mtp_original_session.rs"]
mod session_coupling;
pub(crate) use session_coupling::session_assets_sealed;
pub use session_coupling::{OriginalMtpRopeForm, OriginalMtpSessionPlan, OriginalMtpSessionResources};

#[cfg(test)]
mod role_map_tests {
    use super::*;

    /// (buffer index, byte offset in the arena, size)
    type Span = (usize, usize, usize);

    /// The scalar (prefix) buffers as arena spans; each must fit its physical role.
    fn scalar_spans(arena: &physical_layout::Layout, t: usize) -> Vec<Span> {
        let view = arena.scalar();
        let sizes = Scratch::new(t).expect("scalar layout").sizes;
        let mut scalar: Vec<Span> = Vec::new();
        for (index, size) in sizes.iter().copied().enumerate() {
            assert!(size <= arena_role_size(arena, view.offsets[index]), "scalar {index}");
            scalar.push((index, view.offsets[index], size));
        }
        scalar
    }
    /// The tail buffers that have a physical role, as arena spans.
    fn tail_spans(arena: &physical_layout::Layout, tail: &TailLayout) -> Vec<Span> {
        let mut tails: Vec<Span> = Vec::new();
        for (index, size) in tail.sizes.iter().copied().enumerate() {
            if let Some((role, offset)) = physical_layout::Layout::full_role(index) {
                tails.push((index, arena.offsets[role] + offset, size));
            }
        }
        tails
    }
    /// The scalar spans are disjoint, and overlap a tail span only where Original shares the record.
    fn assert_only_records_shared(t: usize, scalar: &[Span], tails: &[Span]) {
        for (i, a) in scalar.iter().enumerate() {
            for b in &scalar[..i] {
                assert!(a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1, "scalar {} and {} overlap", a.0, b.0);
            }
            for b in tails {
                let overlap = a.1 < b.1 + b.2 && b.1 < a.1 + a.2;
                let intended = matches!((a.0, b.0), (13, 31) | (14, 32));
                assert!(!overlap || intended, "T={t}: scalar {} overlaps tail {}", a.0, b.0);
            }
        }
    }
    /// (buffer index, role, offset in the role, size)
    type RoleSpan = (usize, usize, usize, usize);

    /// Every tail buffer that has a physical role fits it.
    fn role_spans(arena: &physical_layout::Layout, tail: &TailLayout, t: usize) -> Vec<RoleSpan> {
        let mut spans: Vec<RoleSpan> = Vec::new();
        for (index, size) in tail.sizes.iter().copied().enumerate() {
            let Some((role, offset)) = physical_layout::Layout::full_role(index) else {
                continue;
            };
            assert!(
                offset + size <= arena.sizes[role],
                "T={t} tail {index} needs {size} at {offset} of role {role} ({})",
                arena.sizes[role]
            );
            spans.push((index, role, offset, size));
        }
        spans
    }
    /// No two spans of one role overlap.
    fn assert_roles_disjoint(t: usize, spans: &[RoleSpan]) {
        for (i, a) in spans.iter().enumerate() {
            for b in &spans[..i] {
                assert!(
                    a.1 != b.1 || a.2 + a.3 <= b.2 || b.2 + b.3 <= a.2,
                    "T={t} tail {} and {} overlap in role {}",
                    a.0,
                    b.0,
                    a.1
                );
            }
        }
    }

    /// `handle()` places every legacy TailLayout buffer at a literal MtpDrafter
    /// role of the shared physical arena (`Layout::full_role`). Each mapped span
    /// must fit its role and no two may overlap; a permuted table (hit_dst / parts
    /// / hit_slot once pointed at roles 34..36) makes `handle` fail for every draft.
    /// The scalar (prefix) view and the tail view address one arena. The only
    /// legitimate sharing is Original's own: `step_` and `pos_` (scalar 13/14 =
    /// tail 31/32). Anything else overlapping (it once happened to the two
    /// injection buffers) is a data race between the two halves of a round.
    #[test]
    fn scalar_and_tail_views_share_only_step_and_position_records() {
        for t in 1..=8 {
            let tail = TailLayout::new(248_320, t, true).expect("tail layout");
            let arena = physical_layout::Layout::new(t).expect("physical layout");
            let scalar = scalar_spans(&arena, t);
            let tails = tail_spans(&arena, &tail);
            assert_only_records_shared(t, &scalar, &tails);
        }
    }

    fn arena_role_size(arena: &physical_layout::Layout, offset: usize) -> usize {
        let role = arena.offsets.iter().position(|o| *o == offset).expect("role start");
        arena.sizes[role]
    }

    #[test]
    fn tail_buffers_fit_their_physical_roles_without_overlap() {
        for t in 1..=8 {
            for coupled in [false, true] {
                let tail = TailLayout::new(248_320, t, coupled).expect("tail layout");
                let arena = physical_layout::Layout::new(t).expect("physical layout");
                let spans = role_spans(&arena, &tail, t);
                assert_roles_disjoint(t, &spans);
            }
        }
    }
}

#[path = "mtp_original_full_forward/context.rs"]
mod context;
#[path = "mtp_original_full_forward/full_owned.rs"]
mod full_owned;
mod mtp_original_check_batch_program;
mod mtp_original_full_init;
#[path = "mtp_original_full_forward/original_mtp_full_forward.rs"]
mod original_mtp_full_forward;
#[path = "mtp_original_full_forward/original_mtp_retained_prefix.rs"]
mod original_mtp_retained_prefix;
#[path = "mtp_original_full_forward/validate_scalar_prefix.rs"]
mod validate_scalar_prefix;
#[allow(unused_imports)]
use validate_scalar_prefix::chain_mtp_assets;
#[allow(unused_imports)]
use validate_scalar_prefix::daily_mtp;
#[allow(unused_imports)]
use validate_scalar_prefix::fixed_entry;
#[allow(unused_imports)]
use validate_scalar_prefix::mmvf_block;
#[allow(unused_imports)]
use validate_scalar_prefix::push;
#[allow(unused_imports)]
use validate_scalar_prefix::validate_scalar_prefix;
#[path = "mtp_original_full_forward/context_original_mtp_shared_layout.rs"]
mod context_original_mtp_shared_layout;
#[path = "mtp_original_full_forward/full_forward_prefix_program.rs"]
mod full_forward_prefix_program;
#[path = "mtp_original_full_forward/matrix_vector_buffers_and_shape.rs"]
mod matrix_vector_buffers_and_shape;
#[path = "mtp_original_full_forward/original_mtp_forward_program.rs"]
mod original_mtp_forward_program;
#[path = "mtp_original_full_forward/original_mtp_forward_program_original_graph.rs"]
mod original_mtp_forward_program_original_graph;
