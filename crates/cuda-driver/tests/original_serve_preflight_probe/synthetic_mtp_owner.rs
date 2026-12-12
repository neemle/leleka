//! The probe knobs read from the environment and the synthetic MTP owner assembly (`synthetic_mtp`): sizes, layout
//! options and the owner built over uninitialised, correctly sized weights.

use super::*;

pub(super) fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub(super) fn budget() -> usize {
    env_usize("PROBE_BUDGET_GIB", 6) << 30
}

/// The mode17 verifier geometry exactly as `verify_geometry` in the runtime builds it.
pub(super) fn geometry(max_t: usize, max_cells: usize, max_blob: usize) -> OriginalVerifyGeometry {
    let staging_blobs =
        leleka_cuda_driver::OriginalVerifyExtent::staging_blobs_of(&leleka_cuda_driver::FLASH_NEXT, max_t);
    let extent =
        leleka_cuda_driver::OriginalVerifyExtent { max_t, max_cells, max_expert_blob: max_blob, staging_blobs };
    let model = OriginalVerifyGeometry::of_model(leleka_cuda_driver::FLASH_NEXT.geometry.dims(), extent);
    OriginalVerifyGeometry { vocabulary: env_usize("PROBE_VOCAB", 248_320), ..model }
}

/// `prefill_layout_options` of the runtime (original_serve_config.rs).
pub(super) fn layout_options(capacity: usize, max_cells: usize) -> PrefillLayoutOptions {
    PrefillLayoutOptions {
        model: leleka_cuda_driver::FLASH_NEXT.geometry.dims(),
        capacity,
        n_expert: 512,
        qsa_heads: 24,
        qsa_selection: 2051,
        qsa_max_blocks: max_cells / 4 + 2,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: env_usize("PROBE_GU_MAX", 1_408_000),
        mmq_down_max: env_usize("PROBE_DOWN_MAX", 921_600),
        max_expert_blob: env_usize("PROBE_MAX_BLOB", 2_329_600),
        pinned_share: 1.0,
        stream_all_min: 1024,
        ring_override: None,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::Int8 { rows: max_cells * 2, head_dim: 256, without_key: false },
        kv_stage_own: false,
    }
}

//// `(ggml kind, bytes per 10 blocks)` of the embedding kinds `OriginalMtpEmbedding::native` admits
/// (`row_bytes == 10 * per`).
const EMBED_BYTES_PER_TEN_BLOCKS: [(i32, usize); 15] = [
    (16, 66),
    (17, 74),
    (18, 98),
    (20, 144),
    (21, 110),
    (22, 82),
    (23, 136),
    (29, 56),
    (11, 110),
    (12, 144),
    (13, 176),
    (7, 192),
    (8, 272),
    (42, 72),
    (30, 512),
];

/// bytes per 10 blocks of the embedding kinds `OriginalMtpEmbedding::native` admits (`row_bytes == 10 * per`).
pub(super) fn embed_row_bytes(kind: i32) -> usize {
    10 * EMBED_BYTES_PER_TEN_BLOCKS.iter().find(|(k, _)| *k == kind).map_or(110, |(_, per)| *per)
}

/// The drafter ring and its actor.
type SyntheticMtp<'ctx> = (MtpOriginalInt8<'ctx>, OriginalMtpActor<'ctx>);

/// Scalar prefix bank extents: 11 roles.
const SCALAR_EXTENTS: [usize; 11] = [
    10240,
    2560 * 80 * 34,
    40960,
    2560 * 80 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    512 * 80 * 34,
    512 * 80 * 34,
    1024,
    4 * 10240 * 2,
];

/// Full-forward bank extents: 15 roles.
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

/// The shape knobs of one synthetic MTP assembly.
pub(super) struct MtpShape {
    pub(super) max_t: usize,
    pub(super) capacity: usize,
    pub(super) vocab: usize,
    pub(super) coupled: bool,
}

fn alloc_rc<'ctx>(
    context: &'ctx Context<'ctx>,
    bytes: usize,
) -> leleka_cuda_driver::Result<std::rc::Rc<DeviceBuffer<'ctx>>> {
    context.allocate(bytes).map(std::rc::Rc::new)
}

fn alloc_roles<'ctx>(
    context: &'ctx Context<'ctx>,
    extents: &[usize],
    label: &str,
) -> Option<Vec<std::rc::Rc<DeviceBuffer<'ctx>>>> {
    let mut roles = Vec::new();
    for &n in extents {
        roles.push(step!(format!("synthetic {label} role alloc {n}"), alloc_rc(context, n))?);
    }
    Some(roles)
}

/// The scalar prefix bank: 11 roles plus the whole embedding table.
fn scalar_prefix<'ctx>(
    context: &'ctx Context<'ctx>,
    vocab: usize,
) -> Option<std::rc::Rc<OriginalMtpRetainedPrefix<'ctx>>> {
    use std::rc::Rc;
    let embed_kind = env_usize("PROBE_EMBED_KIND", 21) as i32;
    let roles = alloc_roles(context, &SCALAR_EXTENTS, "scalar")?;
    let row_bytes = embed_row_bytes(embed_kind);
    let table = step!("synthetic embedding alloc", alloc_rc(context, row_bytes * vocab))?;
    let descriptor =
        step!("OriginalMtpEmbedding::native", OriginalMtpEmbedding::native(&table, embed_kind, row_bytes, vocab))?;
    let scalar_roles: [Rc<DeviceBuffer>; 11] = roles.try_into().ok().expect("11 roles");
    let scalar = step!(
        "OriginalMtpRetainedScalarWeights::retain",
        OriginalMtpRetainedScalarWeights::retain(context, scalar_roles, Rc::clone(&table), &descriptor)
    )?;
    step!(
        "OriginalMtpRetainedPrefix::from_scalar",
        OriginalMtpRetainedPrefix::from_scalar(Rc::new(scalar)).map(Rc::new)
    )
}

/// The buffers of the full-forward bank.
struct FullBank<'ctx> {
    roles: [std::rc::Rc<DeviceBuffer<'ctx>>; 15],
    experts: std::rc::Rc<DeviceBuffer<'ctx>>,
    head: std::rc::Rc<DeviceBuffer<'ctx>>,
}

/// The full-forward bank: 15 roles, the experts and the native head (lent, or allocated here).
fn full_bank<'ctx>(
    context: &'ctx Context<'ctx>,
    head: Option<std::rc::Rc<DeviceBuffer<'ctx>>>,
    head_kind: u32,
    vocab: usize,
) -> Option<FullBank<'ctx>> {
    let roles = alloc_roles(context, &FULL_EXTENTS, "full")?;
    let roles: [std::rc::Rc<DeviceBuffer>; 15] = roles.try_into().ok().expect("15 roles");
    let experts = step!("synthetic experts alloc", alloc_rc(context, 512 * 1_382_400))?;
    let head_row = step!(format!("native_head_row_bytes({head_kind})"), native_head_row_bytes(head_kind, 2560))?;
    let head = match head {
        Some(head) => head,
        None => step!("synthetic head alloc", alloc_rc(context, head_row * vocab))?,
    };
    eprintln!("PREFLIGHT synthetic mtp banks allocated={}MiB", context.allocated_bytes() >> 20);
    Some(FullBank { roles, experts, head })
}

fn retain_full_weights<'ctx>(
    context: &'ctx Context<'ctx>,
    prefix: std::rc::Rc<OriginalMtpRetainedPrefix<'ctx>>,
    bank: FullBank<'ctx>,
    head_kind: u32,
    vocab: usize,
) -> Option<std::rc::Rc<OriginalMtpRetainedFullWeights<'ctx>>> {
    step!(
        "OriginalMtpRetainedFullWeights::retain",
        OriginalMtpRetainedFullWeights::retain(
            context,
            prefix,
            bank.roles,
            bank.experts,
            FullForwardHead {
                weights: bank.head,
                kind: head_kind,
                rows: vocab,
                id_vocabulary: vocab,
                subset: None,
                dispatch: NativeHeadDispatch::default(),
            },
        )
        .map(std::rc::Rc::new)
    )
}

/// The load plan and its coupled-layout flag, exactly as `OriginalMtpFullOwner::assemble` builds them.
fn load_plan(context: &Context<'_>, shape: &MtpShape) -> Option<(OriginalMtpLoadPlan, bool)> {
    let capture = OriginalMtpCapture {
        device: context.device_ordinal(),
        shape: leleka_cuda_driver::DraftShape::FLASH_NEXT,
        n_expert: 512,
        top_k: 10,
        max_cells: env_usize("PROBE_CELLS", 262_144) as u64,
        max_t: shape.max_t as u64,
        window: MTP_ORIGINAL_WINDOW as i64,
        vocabulary: shape.vocab as u64,
        kv: OriginalMtpKvStartup::ring_int8(20_480),
        coupled_requested: shape.coupled,
    };
    let plan =
        step!("OriginalMtpLoadPlan::new", OriginalMtpLoadPlan::new(capture, 116_099_072).map_err(|e| e.message()))?;
    let layout_coupled = step!("plan.coupled_layout(None)", plan.coupled_layout(None).map_err(|e| e.message()))?;
    Some((plan, layout_coupled))
}

/// The load meter and the shared MTP layout (ring, scalar prefill, full forward) over the retained weights.
struct Opened<'ctx> {
    meter: OriginalMtpLoadMeter,
    ring: MtpOriginalInt8<'ctx>,
    scalar_prefill: OriginalMtpScalarPrefill<'ctx>,
    full: OriginalMtpFullForward<'ctx>,
}

fn open_layout<'ctx>(
    context: &'ctx Context<'ctx>,
    weights: &std::rc::Rc<OriginalMtpRetainedFullWeights<'ctx>>,
    layout_coupled: bool,
    shape: &MtpShape,
) -> Option<Opened<'ctx>> {
    let meter = OriginalMtpLoadMeter::start(context);
    let (ring, scalar_prefill, full) = step!(
        "original_mtp_shared_layout_with_ring",
        context.original_mtp_shared_layout_with_ring(
            std::rc::Rc::clone(weights),
            shape.max_t,
            shape.capacity,
            layout_coupled
        )
    )?;
    eprintln!("PREFLIGHT mtp shared layout allocated={}MiB", context.allocated_bytes() >> 20);
    Some(Opened { meter, ring, scalar_prefill, full })
}

fn adopt_actor<'ctx>(
    context: &'ctx Context<'ctx>,
    plan: OriginalMtpLoadPlan,
    opened: Opened<'ctx>,
    weights: std::rc::Rc<OriginalMtpRetainedFullWeights<'ctx>>,
) -> Option<SyntheticMtp<'ctx>> {
    let Opened { meter, ring, scalar_prefill, full } = opened;
    let Some(drafter) = step!("OriginalMtpDrafter::new(full, scalar)", OriginalMtpDrafter::new(full, scalar_prefill))
    else {
        let _ = ring.close();
        return None;
    };
    let Some(evidence) = step!("meter.finish", meter.finish(context, None, 0).map_err(|e| e.message().to_owned()))
    else {
        let _ = drafter.close();
        let _ = ring.close();
        return None;
    };
    let parts = OriginalMtpLoadedParts { drafter, ring: &ring, weights: std::rc::Rc::clone(&weights) };
    let actor = step!(
        "OriginalMtpActor::adopt",
        OriginalMtpActor::adopt(context, plan, parts, evidence).map_err(|e| e.message().to_owned())
    );
    let Some(actor) = actor else {
        let _ = ring.close();
        return None;
    };
    eprintln!("PREFLIGHT actor vram={}MiB device={}", actor.vram_bytes() >> 20, actor.device());
    Some((ring, actor))
}

/// `OriginalMtpFullOwner::assemble` over SYNTHETIC (uninitialised, correctly sized) weights: the retained
/// bank, `original_mtp_shared_layout_with_ring` (every `mtp_original_*` module load and pin), the drafter, the
/// load plan/meter and `OriginalMtpActor::adopt`. Nothing is launched; the bytes are not model weights.
/// `head` lends the native-head allocation (as `OriginalNativeOutput::mtp_head` does); `None` allocates one.
pub(super) fn synthetic_mtp<'ctx>(
    context: &'ctx Context<'ctx>,
    head: Option<std::rc::Rc<DeviceBuffer<'ctx>>>,
    head_kind: u32,
    shape: MtpShape,
) -> Option<SyntheticMtp<'ctx>> {
    let vocab = shape.vocab;
    let prefix = scalar_prefix(context, vocab)?;
    // ---- full-forward bank
    let bank = full_bank(context, head, head_kind, vocab)?;
    let weights = retain_full_weights(context, prefix, bank, head_kind, vocab)?;
    // ---- plan + meter exactly as OriginalMtpFullOwner::assemble does
    let (plan, layout_coupled) = load_plan(context, &shape)?;
    let opened = open_layout(context, &weights, layout_coupled, &shape)?;
    adopt_actor(context, plan, opened, weights)
}

pub(super) fn env_list(name: &str, default: &str) -> Vec<u32> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_owned())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}
