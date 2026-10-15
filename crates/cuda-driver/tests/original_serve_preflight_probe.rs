//! Model-free GPU preflight of `OriginalServeStack::open` / `serve()` (bring-up debugging).
//!
//! Every test builds device objects the serve path constructs WITHOUT needing model weights, one per step, and
//! prints `PREFLIGHT <step> ok|ERR: <driver error>` (no panic on the first refusal, so one run reports every
//! trap). A pin mismatch on a sealed asset only shows when the owning object is first constructed, which is what
//! these steps do. Nothing here is a numerical check; no model, shard, capture or credential is read.
//!
//! Run (one thread, or the process-wide GPU lock below serializes them anyway):
//!   cargo test --locked --release -p leleka-cuda-driver --features cuda-driver --test original_serve_preflight_probe \
//!     -- --ignored --nocapture --test-threads=1
//!
//! Environment overrides (all optional):
//!   PROBE_BUDGET_GIB       context budget in GiB                            (default 6)
//!   PROBE_CAPACITY         prompt chunk capacity of the prefill arena       (default 1024)
//!   PROBE_MAX_T            verifier window width / MTP max_t                (default 8)
//!   PROBE_CELLS            serving cell count `max_cells`                   (default 262144, the trained context)
//!   PROBE_GU_MAX/DOWN_MAX/MAX_BLOB   per-expert byte sizes the arena is carved from
//!                          (defaults: IQ3_S gate+up 1408000, IQ4_NL down 921600, blob 2329600)
//!   PROBE_HEAD_KIND        ggml type id of the native output head           (default 14, Q6_K)
//!   PROBE_VOCAB            vocabulary                                       (default 248320)
use leleka_cuda_driver::*;
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

macro_rules! step {
    ($name:expr, $e:expr) => {{
        match $e {
            Ok(v) => {
                eprintln!("PREFLIGHT {} ok", $name);
                Some(v)
            }
            Err(e) => {
                eprintln!("PREFLIGHT {} ERR: {e:?}", $name);
                None
            }
        }
    }};
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn budget() -> usize {
    env_usize("PROBE_BUDGET_GIB", 6) << 30
}

/// The mode17 verifier geometry exactly as `verify_geometry` in the runtime builds it.
fn geometry(max_t: usize, max_cells: usize, max_blob: usize) -> OriginalVerifyGeometry {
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
fn layout_options(capacity: usize, max_cells: usize) -> PrefillLayoutOptions {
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

/// Which gating assets the build itself reports as unsealed (no GPU needed beyond the process).
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_00_sealed_asset_report() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let status = original_serve_asset_status();
    let mut unsealed = 0;
    for a in &status {
        if !a.sealed {
            unsealed += 1;
        }
        eprintln!("PREFLIGHT asset {:?} {} sealed={}", a.kind, a.name, a.sealed);
    }
    eprintln!("PREFLIGHT assets total={} unsealed={unsealed} window_unsealed={:?}", status.len(), unsealed_window_assets());
    eprintln!("PREFLIGHT UNBOUND_PRODUCERS={UNBOUND_PRODUCERS:?}");
    let serving = serving_context();
    eprintln!("PREFLIGHT serving_cells={}", serving.geometry.cells());
}

/// Device limits the sealed kernels assume (compute capability 12, shared-memory opt-in, SM count).
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_01_device_limits() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget()).expect("context");
    let (free, total) = context.memory_info().expect("memory_info");
    eprintln!("PREFLIGHT context ok budget={}GiB free={}MiB total={}MiB", budget() >> 30, free >> 20, total >> 20);
    let bank = step!("original_verify_bank(geometry)", context.original_verify_bank(geometry(8, env_usize("PROBE_CELLS", 262_144), 2_329_600)));
    drop(bank);
}

/// Every no-weight constructor that the first request builds lazily (after `open`), or `open` builds without weights.
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_10_lazy_constructors() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget()).expect("context");
    let capacity = env_usize("PROBE_CAPACITY", 1024);
    let max_t = env_usize("PROBE_MAX_T", 8);
    let vocab = env_usize("PROBE_VOCAB", 248_320);

    let _a = step!("original_sampler(rows 8, vocab, history 4096)", context.original_sampler(8, vocab, 4096));
    let _b = step!("original_gpu_stream(BlockingCapture)", context.original_gpu_stream(OriginalStreamKind::BlockingCapture));
    let _c = step!("original_gpu_stream(NonBlocking)", context.original_gpu_stream(OriginalStreamKind::NonBlocking));
    let _d = step!("original_gpu_event(Completion)", context.original_gpu_event(OriginalEventKind::Completion));
    let _e = step!("original_gpu_event(Timing)", context.original_gpu_event(OriginalEventKind::Timing));
    let _f = step!("original_default_gpu_stream", context.original_default_gpu_stream());
    let _g = step!("original_ple_history(9*10240 zeros)", context.original_ple_history(&vec![0.0f32; 9 * 10240]));
    let _h = step!("native_batch_workspace", context.native_batch_workspace());
    let _i = step!("gdn_row_queue", context.gdn_row_queue());
    let _j = step!("routed_stage_finite_guard", context.routed_stage_finite_guard());
    let _k = step!("routed_group_workspace", context.routed_group_workspace());
    let _l = step!("routed_resident_queue", context.routed_resident_queue());
    let _m = step!("mtp_input_workspace", context.mtp_input_workspace());
    let _n = step!("native_mmq_workspace", context.native_mmq_workspace());
    let _o = step!("native_integer_iq3_mmq_workspace", context.native_integer_iq3_mmq_workspace());
    let _p = step!("mtp_dense_kv_ring", context.mtp_dense_kv_ring());
    let _q = step!("shared_expert_workspace", context.shared_expert_workspace());
    let _r = step!("moe_prefill_batch", context.moe_prefill_batch());
    let _s = step!("head_greedy_workspace", context.head_greedy_workspace());
    let _t = step!("mapped_expert_copy_scratch", context.mapped_expert_copy_scratch());
    let _u = step!("mtp_original_int8(max_t)", context.mtp_original_int8(max_t));
    let _v = step!("qsa_native_decode", context.qsa_native_decode());
    let _w = step!("qsa_native_gate", context.qsa_native_gate());
    let _x = step!("qsa_prompt_stage", context.qsa_prompt_stage());
    let _y = step!("original_moe_prompt_device(capacity)", context.original_moe_prompt_device(capacity));
    let _z = step!("original_mmq_copy_schedule(32)", context.original_mmq_copy_schedule(32));
    let streams = vec![0.0f32; capacity * 10240];
    let _a1 = step!("gr_native_prompt_batch(capacity)", context.gr_native_prompt_batch(capacity, &streams, GrNativeProfile::HighOnly));
    let _a2 = step!("gdn_prefill_batch_for_prompt(capacity)", context.gdn_prefill_batch_for_prompt(capacity));
    let _a3 = step!("ple_batch_queue_for_prompt(capacity)", context.ple_batch_queue_for_prompt(PleBf16Mode::HighOnly, capacity));
    let _a4 = step!("qsa_native_batch_workspace_for_prompt(capacity)", context.qsa_native_batch_workspace_for_prompt(QsaNativePacking::HighOnly, capacity));
    let _a5 = step!("qsa_prompt_index_workspace_for_capacity", context.qsa_prompt_index_workspace_for_capacity(capacity));
    let _a6 = step!("qsa_prompt_attention_for_capacity", context.qsa_prompt_attention_for_capacity(capacity));
    let _a7 = step!("qsa_prompt_kv", context.qsa_prompt_kv());
    let _a8 = step!("original_qsa_resident_scalar_index", context.original_qsa_resident_scalar_index());
    let _a9 = step!("mtp_original_int8 vocabulary guard", Ok::<_, Error>(vocab));
}

/// `OriginalServeStack::open` -> `context.original_prefill_arena(layout)` (sized from the blob byte sizes).
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_20_prefill_arena() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget()).expect("context");
    let capacity = env_usize("PROBE_CAPACITY", 1024);
    let cells = env_usize("PROBE_CELLS", 262_144);
    let options = layout_options(capacity, cells);
    match options.carve() {
        Ok(layout) => eprintln!(
            "PREFLIGHT arena layout borrowed={}MiB separately_owned={}MiB source_needed={}MiB shared_region={}MiB ring_slots={}",
            layout.borrowed_bytes >> 20,
            layout.separately_owned_bytes >> 20,
            layout.source_bytes_needed >> 20,
            layout.shared_region_bytes >> 20,
            layout.ring_slots
        ),
        Err(e) => eprintln!("PREFLIGHT arena carve ERR: {e:?}"),
    }
    let arena = step!("original_prefill_arena(layout)", context.original_prefill_arena(options));
    if let Some(arena) = &arena {
        eprintln!("PREFLIGHT arena physically_owned={}MiB capacity={}", arena.physically_owned_bytes() >> 20, arena.capacity());
    }
    eprintln!("PREFLIGHT context allocated={}MiB", context.allocated_bytes() >> 20);
}

/// bytes per 10 blocks of the embedding kinds `OriginalMtpEmbedding::native` admits (`row_bytes == 10 * per`).
fn embed_row_bytes(kind: i32) -> usize {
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
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_30_synthetic_mtp_full_owner() {
    use std::rc::Rc;
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget()).expect("context");
    let max_t = env_usize("PROBE_MAX_T", 8);
    let capacity = env_usize("PROBE_CAPACITY", 1024);
    let vocab = env_usize("PROBE_VOCAB", 248_320);
    let head_kind = env_usize("PROBE_HEAD_KIND", 21) as u32;
    let embed_kind = env_usize("PROBE_EMBED_KIND", 21) as i32;
    let coupled = env_usize("PROBE_COUPLED", 1) != 0;
    let alloc = |bytes: usize| context.allocate(bytes);
    let rc = |bytes: usize| alloc(bytes).map(Rc::new);

    // ---- scalar prefix bank (11 roles + the whole embedding table)
    let extents = [10240, 2560 * 80 * 34, 40960, 2560 * 80 * 34, 40960, 320 * 10240 * 2, 10240 * 320 * 2, 512 * 80 * 34, 512 * 80 * 34, 1024, 4 * 10240 * 2];
    let roles: Vec<_> = extents.iter().map(|&n| rc(n)).collect();
    if let Some(e) = roles.iter().find_map(|r| r.as_ref().err()) {
        eprintln!("PREFLIGHT synthetic scalar roles alloc ERR: {e:?}");
        return;
    }
    let roles: Vec<_> = roles.into_iter().map(Result::unwrap).collect();
    let row_bytes = embed_row_bytes(embed_kind);
    let table = match rc(row_bytes * vocab) {
        Ok(t) => t,
        Err(e) => return eprintln!("PREFLIGHT synthetic embedding alloc ERR: {e:?}"),
    };
    let descriptor = step!("OriginalMtpEmbedding::native", OriginalMtpEmbedding::native(&table, embed_kind, row_bytes, vocab));
    let Some(descriptor) = descriptor else { return };
    let scalar_roles: [Rc<DeviceBuffer>; 11] = roles.try_into().ok().expect("11 roles");
    let scalar = step!(
        "OriginalMtpRetainedScalarWeights::retain",
        OriginalMtpRetainedScalarWeights::retain(&context, scalar_roles, Rc::clone(&table), &descriptor)
    );
    let Some(scalar) = scalar else { return };
    let prefix = step!("OriginalMtpRetainedPrefix::from_scalar", OriginalMtpRetainedPrefix::from_scalar(Rc::new(scalar)).map(Rc::new));
    let Some(prefix) = prefix else { return };

    // ---- full-forward bank
    let full_extents: [usize; 15] = [
        12288 * 80 * 34, 1024, 2560 * 192 * 34, 40960, 320 * 10240 * 2, 10240 * 320 * 2, 4 * 10240 * 2, 512 * 2560 * 2,
        640 * 80 * 34, 640 * 80 * 34, 2560 * 20 * 34, 5120, 40960, 320 * 10240 * 2, 10240 * 320 * 2,
    ];
    let full_roles: Vec<_> = full_extents.iter().map(|&n| rc(n)).collect();
    if let Some(e) = full_roles.iter().find_map(|r| r.as_ref().err()) {
        return eprintln!("PREFLIGHT synthetic full roles alloc ERR: {e:?}");
    }
    let full_roles: Vec<_> = full_roles.into_iter().map(Result::unwrap).collect();
    let full_roles: [Rc<DeviceBuffer>; 15] = full_roles.try_into().ok().expect("15 roles");
    let experts = match rc(512 * 1_382_400) {
        Ok(b) => b,
        Err(e) => return eprintln!("PREFLIGHT synthetic experts alloc ERR: {e:?}"),
    };
    let head_row = match native_head_row_bytes(head_kind, 2560) {
        Ok(n) => n,
        Err(e) => return eprintln!("PREFLIGHT native_head_row_bytes({head_kind}) ERR: {e:?}"),
    };
    let head = match rc(head_row * vocab) {
        Ok(b) => b,
        Err(e) => return eprintln!("PREFLIGHT synthetic head alloc ERR: {e:?}"),
    };
    eprintln!("PREFLIGHT synthetic banks allocated={}MiB", context.allocated_bytes() >> 20);
    let weights = step!(
        "OriginalMtpRetainedFullWeights::retain",
        OriginalMtpRetainedFullWeights::retain(
            &context, prefix, full_roles, experts, head, head_kind, vocab, vocab, None, NativeHeadDispatch::default()
        )
        .map(Rc::new)
    );
    let Some(weights) = weights else { return };

    // ---- plan + meter exactly as OriginalMtpFullOwner::assemble does
    let capture = OriginalMtpCapture {
        device: context.device_ordinal(),
        n_expert: 512,
        top_k: 10,
        max_cells: env_usize("PROBE_CELLS", 262_144) as u64,
        max_t: max_t as u64,
        window: MTP_ORIGINAL_WINDOW as i64,
        vocabulary: vocab as u64,
        kv: OriginalMtpKvStartup::ring_int8(20_480),
        coupled_requested: coupled,
    };
    let plan = step!("OriginalMtpLoadPlan::new", OriginalMtpLoadPlan::new(capture, 116_099_072).map_err(|e| e.message()));
    let Some(plan) = plan else { return };
    let layout_coupled = step!("plan.coupled_layout(None)", plan.coupled_layout(None).map_err(|e| e.message()));
    let Some(layout_coupled) = layout_coupled else { return };
    let meter = OriginalMtpLoadMeter::start(&context);
    let layout = step!(
        "original_mtp_shared_layout_with_ring",
        context.original_mtp_shared_layout_with_ring(Rc::clone(&weights), max_t, capacity, layout_coupled)
    );
    let Some((ring, scalar_prefill, full)) = layout else { return };
    eprintln!("PREFLIGHT shared layout allocated={}MiB", context.allocated_bytes() >> 20);
    let drafter = step!("OriginalMtpDrafter::new(full, scalar)", OriginalMtpDrafter::new(full, scalar_prefill));
    let Some(drafter) = drafter else {
        let _ = ring.close();
        return;
    };
    let evidence = step!("meter.finish", meter.finish(&context, None, 0).map_err(|e| e.message().to_owned()));
    let Some(evidence) = evidence else {
        let _ = drafter.close();
        let _ = ring.close();
        return;
    };
    let actor = step!(
        "OriginalMtpActor::adopt",
        OriginalMtpActor::adopt(&context, plan, drafter, &ring, Rc::clone(&weights), evidence).map_err(|e| e.message().to_owned())
    );
    if let Some(actor) = actor {
        eprintln!("PREFLIGHT actor vram={}MiB device={}", actor.vram_bytes() >> 20, actor.device());
        let _ = step!("actor.close", actor.close());
    }
    let _ = step!("ring.close", ring.close());
    eprintln!("PREFLIGHT context allocated={}MiB", context.allocated_bytes() >> 20);
}
