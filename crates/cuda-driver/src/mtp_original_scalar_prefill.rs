//! Literal MtpDrafter::record_forward(full=false), groups <= actual max_t.
//! Private child of Original prefill. K/V, Q8 scratch and mapped host are the
//! actual MtpOriginalInt8 owner; no half-cache or batch-GEMM substitution.
use super::{
    BufferHandle, CHUNKS, CStr, Context, DeviceBuffer, DraftKvOutcome, DraftKvPolicy, ENTRIES, EmbeddingKind, Error,
    HOST_OFFSETS, KV_ENTRIES, MTP_ORIGINAL_MAX_CELLS, MTP_ORIGINAL_PINNED_HOST_BYTES, MTP_ORIGINAL_WINDOW,
    MtpInt8OwnerId, MtpInt8Snapshot, MtpOriginalInt8, MtpOriginalRingResources, NativeBatchWorkspace,
    OriginalDeviceResidual, OriginalMtpEmbedding, OriginalMtpPrefill, OriginalMtpPrefillWeights, OriginalPromptRows,
    OriginalPromptSpan, PAGE_BYTES, Page, PrefillRows, RESERVE_BYTES, Rc, RecordRun, Result, SCRATCH_FLOATS,
    TAIL_ENTRIES, abi, aligned, checked, combine, ring_state, zero_bytes,
};
#[allow(unsafe_code)]
#[path = "mtp_original_scalar_ffi.rs"]
mod scalar_abi;
use crate::{OriginalGpuStream, OriginalGraphKey, OriginalGraphRegistry, OriginalGraphResources, OriginalStreamKind};
use abi::LaunchShape;
use scalar_abi::{Arg, Arguments, Module};
#[path = "mtp_original_scalar_weights.rs"]
mod retained_weights;
pub use retained_weights::OriginalMtpRetainedScalarWeights;
#[allow(unsafe_code)]
#[path = "mtp_original_scalar_mapped.rs"]
mod mapped_records;
use std::cell::RefCell;
#[allow(unsafe_code)]
#[path = "mtp_original_physical_layout.rs"]
mod physical_layout;
struct OriginalLayoutSetup<'ctx> {
    layout: physical_layout::Layout,
    bank: Rc<DeviceBuffer<'ctx>>,
    mapped: Rc<RefCell<physical_layout::Records>>,
}
struct GraphResources<'ctx> {
    context: &'ctx Context<'ctx>,
    modules: [Rc<Module>; 6],
    scratch: Rc<DeviceBuffer<'ctx>>,
    records: Rc<DeviceBuffer<'ctx>>,
    status: Rc<DeviceBuffer<'ctx>>,
    mapped: Rc<RefCell<Option<mapped_records::MappedOwner>>>,
    ring: MtpOriginalRingResources<'ctx>,
    weights: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    commands: Vec<ScalarCommand>,
}

const MAX_PROMPT: usize = 8192;
const SCALAR_FLAGS: usize = 16;
const GR_ENTRIES: &[&CStr] = &[
    c"mtp_scalar_gr_norm",
    c"mtp_scalar_gr_split",
    c"mtp_scalar_gr_staged",
    c"mtp_scalar_gr_up",
    c"mtp_scalar_gr_down1280",
    c"mtp_scalar_gr_down2560",
];
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OriginalMtpGrVariant {
    Plain,
    Split,
    Staged,
}
/// Actual Original policy result, not an attestation about inputs/weights.
/// GR_V3 is deliberately a separate producer, not substituted here.
pub struct OriginalMtpScalarPolicy {
    pub gr: OriginalMtpGrVariant,
    pub per_group_sync: bool,
    pub kv: DraftKvPolicy,
}
pub struct OriginalMtpScalarWeights<'a, 'ctx> {
    pub input: OriginalMtpPrefillWeights<'a, 'ctx>,
    pub gr_inject: &'a DeviceBuffer<'ctx>,
}
// Actual first twelve Original input/read roles plus token,step,position. One
// whole physical owner, each closed range derives from this exact carve.
struct Scratch {
    sizes: [usize; 16],
    offsets: [usize; 16],
    bytes: usize,
}

#[path = "mtp_original_full_forward.rs"]
mod full_forward;
pub(crate) use full_forward::session_assets_sealed;
pub use full_forward::{
    CompletedOriginalMtpDraft, OriginalMtpDraftProgram, OriginalMtpDrafter, OriginalMtpForwardProgram,
    OriginalMtpFullForward, OriginalMtpFullPolicy, OriginalMtpRetainedFullWeights, OriginalMtpRetainedPrefix,
    OriginalMtpStepOutput,
};
enum ScalarCommand {
    Kernel { asset: usize, index: usize, shape: LaunchShape, args: Arguments },
    Copy { dst: u64, src: u64, bytes: usize },
}
/// The device addresses of one Q8 projection: the weight, the quantised activations and the output.
#[derive(Clone, Copy)]
struct ProjectionBuffers {
    weight: u64,
    quantised: u64,
    output: u64,
}
/// What the scalar draft K/V of a prompt is computed from: the ring snapshot it continues, the retained weights and
/// the policy (the scalar counterpart of `DraftKvSources`).
pub struct ScalarDraftKvSources<'a, 'ctx> {
    pub prior: &'a MtpInt8Snapshot,
    pub retained: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    pub policy: &'a OriginalMtpScalarPolicy,
}
/// Real affine scalar producer. Cached Original capture must retain this owner
/// AND genuine model-lifetime whole weights (see the explicit graph handoff).
pub struct OriginalMtpScalarPrefill<'ctx> {
    context: &'ctx Context<'ctx>,
    max_t: usize,
    prompt_cap: usize,
    modules: [Option<Rc<Module>>; 6],
    scratch: Option<Rc<DeviceBuffer<'ctx>>>,
    records: Option<Rc<DeviceBuffer<'ctx>>>,
    status: Option<Rc<DeviceBuffer<'ctx>>>,
    layout: Scratch,
    original_layout: Option<physical_layout::Layout>,
    shared_limit: usize,
    plain_tile: usize,
    stream: Option<OriginalGpuStream<'ctx>>,
    failed: bool,
    graphs: Option<OriginalGraphRegistry<'ctx, GraphResources<'ctx>>>,
    mapped: Rc<RefCell<Option<mapped_records::MappedOwner>>>,
    retained: Option<Rc<OriginalMtpRetainedScalarWeights<'ctx>>>,
    ring_id: Option<MtpInt8OwnerId>,
    policy_key: Option<[u32; 9]>,
    pending_host: Vec<Vec<u8>>,
    graph_metadata_bytes: usize,
    has_pending: bool,
}

#[path = "mtp_original_scalar_graph.rs"]
mod graph;

#[cfg(test)]
#[path = "mtp_original_scalar_short_gpu.rs"]
mod short_prompt_gpu;

#[path = "mtp_original_scalar_prefill/graph_resources_original_graph_resources.rs"]
mod graph_resources_original_graph_resources;
#[path = "mtp_original_scalar_prefill/original_mtp_scalar_prefill.rs"]
mod original_mtp_scalar_prefill;
#[path = "mtp_original_scalar_prefill/original_mtp_scalar_prefill_drop.rs"]
mod original_mtp_scalar_prefill_drop;
