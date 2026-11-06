//! Moved out of the parent module by STRA-338: fn env_usize, fn budget, fn geometry, fn layout_options, fn embed_row_bytes, fn synthetic_mtp ....

#[allow(unused_imports)]
use super::*;

pub(super) fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

pub(super) fn budget() -> usize {
    env_usize("PROBE_BUDGET_GIB", 6) << 30
}

/// The mode17 verifier geometry exactly as `verify_geometry` in the runtime builds it.
pub(super) fn geometry(max_t: usize, max_cells: usize, max_blob: usize) -> OriginalVerifyGeometry {
    OriginalVerifyGeometry {
        max_t,
        n: 2560,
        hc: 4,
        lr: 320,
        ff: 640,
        experts: 512,
        k: 10,
        channels: 10240,
        value_heads: 48,
        key_heads: 16,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        index_heads: 4,
        index_dim: 128,
        index_block: 4,
        selection: 2051,
        max_cells,
        vocabulary: env_usize("PROBE_VOCAB", 248_320),
        max_expert_blob: max_blob,
    }
}

/// `prefill_layout_options` of the runtime (original_serve_config.rs).
pub(super) fn layout_options(capacity: usize, max_cells: usize) -> PrefillLayoutOptions {
    PrefillLayoutOptions {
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

/// bytes per 10 blocks of the embedding kinds `OriginalMtpEmbedding::native` admits (`row_bytes == 10 * per`).
pub(super) fn embed_row_bytes(kind: i32) -> usize {
    10 * match kind {
        16 => 66,
        17 => 74,
        18 => 98,
        20 => 144,
        21 => 110,
        22 => 82,
        23 => 136,
        29 => 56,
        11 => 110,
        12 => 144,
        13 => 176,
        7 => 192,
        8 => 272,
        42 => 72,
        30 => 512,
        _ => 110,
    }
}

/// `OriginalMtpFullOwner::assemble` over SYNTHETIC (uninitialised, correctly sized) weights: the retained
/// bank, `original_mtp_shared_layout_with_ring` (every `mtp_original_*` module load and pin), the drafter, the
/// load plan/meter and `OriginalMtpActor::adopt`. Nothing is launched; the bytes are not model weights.
/// `head` lends the native-head allocation (as `OriginalNativeOutput::mtp_head` does); `None` allocates one.
#[allow(clippy::too_many_arguments)]
pub(super) fn synthetic_mtp<'ctx>(
    context: &'ctx Context<'ctx>,
    head: Option<std::rc::Rc<DeviceBuffer<'ctx>>>,
    head_kind: u32,
    vocab: usize,
    mtp_max_t: usize,
    capacity: usize,
    coupled: bool,
) -> Option<(MtpOriginalInt8<'ctx>, OriginalMtpActor<'ctx>)> {
    use std::rc::Rc;
    let embed_kind = env_usize("PROBE_EMBED_KIND", 21) as i32;
    let alloc = |bytes: usize| context.allocate(bytes);
    let rc = |bytes: usize| alloc(bytes).map(Rc::new);

    // ---- scalar prefix bank (11 roles + the whole embedding table)
    let extents = [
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
    let mut roles = Vec::new();
    for &n in &extents {
        roles.push(step!(format!("synthetic scalar role alloc {n}"), rc(n))?);
    }
    let row_bytes = embed_row_bytes(embed_kind);
    let table = step!("synthetic embedding alloc", rc(row_bytes * vocab))?;
    let descriptor =
        step!("OriginalMtpEmbedding::native", OriginalMtpEmbedding::native(&table, embed_kind, row_bytes, vocab))?;
    let scalar_roles: [Rc<DeviceBuffer>; 11] = roles.try_into().ok().expect("11 roles");
    let scalar = step!(
        "OriginalMtpRetainedScalarWeights::retain",
        OriginalMtpRetainedScalarWeights::retain(context, scalar_roles, Rc::clone(&table), &descriptor)
    )?;
    let prefix = step!(
        "OriginalMtpRetainedPrefix::from_scalar",
        OriginalMtpRetainedPrefix::from_scalar(Rc::new(scalar)).map(Rc::new)
    )?;

    // ---- full-forward bank
    let full_extents: [usize; 15] = [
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
    let mut full_roles = Vec::new();
    for &n in &full_extents {
        full_roles.push(step!(format!("synthetic full role alloc {n}"), rc(n))?);
    }
    let full_roles: [Rc<DeviceBuffer>; 15] = full_roles.try_into().ok().expect("15 roles");
    let experts = step!("synthetic experts alloc", rc(512 * 1_382_400))?;
    let head_row = step!(format!("native_head_row_bytes({head_kind})"), native_head_row_bytes(head_kind, 2560))?;
    let head = match head {
        Some(head) => head,
        None => step!("synthetic head alloc", rc(head_row * vocab))?,
    };
    eprintln!("PREFLIGHT synthetic mtp banks allocated={}MiB", context.allocated_bytes() >> 20);
    let weights = step!(
        "OriginalMtpRetainedFullWeights::retain",
        OriginalMtpRetainedFullWeights::retain(
            context,
            prefix,
            full_roles,
            experts,
            head,
            head_kind,
            vocab,
            vocab,
            None,
            NativeHeadDispatch::default()
        )
        .map(Rc::new)
    )?;

    // ---- plan + meter exactly as OriginalMtpFullOwner::assemble does
    let capture = OriginalMtpCapture {
        device: context.device_ordinal(),
        n_expert: 512,
        top_k: 10,
        max_cells: env_usize("PROBE_CELLS", 262_144) as u64,
        max_t: mtp_max_t as u64,
        window: MTP_ORIGINAL_WINDOW as i64,
        vocabulary: vocab as u64,
        kv: OriginalMtpKvStartup::ring_int8(20_480),
        coupled_requested: coupled,
    };
    let plan =
        step!("OriginalMtpLoadPlan::new", OriginalMtpLoadPlan::new(capture, 116_099_072).map_err(|e| e.message()))?;
    let layout_coupled = step!("plan.coupled_layout(None)", plan.coupled_layout(None).map_err(|e| e.message()))?;
    let meter = OriginalMtpLoadMeter::start(context);
    let (ring, scalar_prefill, full) = step!(
        "original_mtp_shared_layout_with_ring",
        context.original_mtp_shared_layout_with_ring(Rc::clone(&weights), mtp_max_t, capacity, layout_coupled)
    )?;
    eprintln!("PREFLIGHT mtp shared layout allocated={}MiB", context.allocated_bytes() >> 20);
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
    let actor = step!(
        "OriginalMtpActor::adopt",
        OriginalMtpActor::adopt(context, plan, drafter, &ring, Rc::clone(&weights), evidence)
            .map_err(|e| e.message().to_owned())
    );
    let Some(actor) = actor else {
        let _ = ring.close();
        return None;
    };
    eprintln!("PREFLIGHT actor vram={}MiB device={}", actor.vram_bytes() >> 20, actor.device());
    Some((ring, actor))
}

pub(super) fn env_list(name: &str, default: &str) -> Vec<u32> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_owned())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}
