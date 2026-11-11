//! Tests of original_serve_preflight_probe by topic (moved out of the test file by STRA-338):
//! preflight_00_sealed_asset_report, preflight_01_device_limits, preflight_10_lazy_constructors,
//! preflight_20_prefill_arena ....

#[allow(unused_imports)]
use super::*;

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
    eprintln!(
        "PREFLIGHT assets total={} unsealed={unsealed} window_unsealed={:?}",
        status.len(),
        unsealed_window_assets()
    );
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
    let bank = step!(
        "original_verify_bank(geometry)",
        context.original_verify_bank(geometry(8, env_usize("PROBE_CELLS", 262_144), 2_329_600))
    );
    drop(bank);
}

//// The knobs of the lazy-constructor sweep.
#[derive(Clone, Copy)]
struct LazyKnobs {
    capacity: usize,
    max_t: usize,
    vocab: usize,
}

// The constructors are built in three stages that call the next one as their last statement: every object a stage
// builds stays alive until the whole sweep ends and drops in reverse order of construction, as in one flat function.
fn lazy_stage_1(context: &Context<'_>, knobs: LazyKnobs) {
    let vocab = knobs.vocab;
    let _a = step!("original_sampler(rows 8, vocab, history 4096)", context.original_sampler(8, vocab, 4096));
    let _b =
        step!("original_gpu_stream(BlockingCapture)", context.original_gpu_stream(OriginalStreamKind::BlockingCapture));
    let _c = step!("original_gpu_stream(NonBlocking)", context.original_gpu_stream(OriginalStreamKind::NonBlocking));
    let _d = step!("original_gpu_event(Completion)", context.original_gpu_event(OriginalEventKind::Completion));
    let _e = step!("original_gpu_event(Timing)", context.original_gpu_event(OriginalEventKind::Timing));
    let _f = step!("original_default_gpu_stream", context.original_default_gpu_stream());
    let _g = step!("original_ple_history(9*10240 zeros)", context.original_ple_history(&vec![0.0f32; 9 * 10240]));
    let _h = step!("native_batch_workspace", context.native_batch_workspace());
    let _i = step!("gdn_row_queue", context.gdn_row_queue());
    let _j = step!("routed_stage_finite_guard", context.routed_stage_finite_guard());
    let _k = step!("routed_group_workspace", context.routed_group_workspace());
    lazy_stage_2(context, knobs);
}

fn lazy_stage_2(context: &Context<'_>, knobs: LazyKnobs) {
    let (capacity, max_t) = (knobs.capacity, knobs.max_t);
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
    lazy_stage_3(context, knobs);
}

fn lazy_stage_3(context: &Context<'_>, knobs: LazyKnobs) {
    let (capacity, vocab) = (knobs.capacity, knobs.vocab);
    let streams = vec![0.0f32; capacity * 10240];
    let _a1 = step!(
        "gr_native_prompt_batch(capacity)",
        context.gr_native_prompt_batch(capacity, &streams, GrNativeProfile::HighOnly)
    );
    let _a2 = step!("gdn_prefill_batch_for_prompt(capacity)", context.gdn_prefill_batch_for_prompt(capacity));
    let _a3 = step!(
        "ple_batch_queue_for_prompt(capacity)",
        context.ple_batch_queue_for_prompt(PleBf16Mode::HighOnly, capacity)
    );
    let _a4 = step!(
        "qsa_native_batch_workspace_for_prompt(capacity)",
        context.qsa_native_batch_workspace_for_prompt(QsaNativePacking::HighOnly, capacity)
    );
    let _a5 =
        step!("qsa_prompt_index_workspace_for_capacity", context.qsa_prompt_index_workspace_for_capacity(capacity));
    let _a6 = step!("qsa_prompt_attention_for_capacity", context.qsa_prompt_attention_for_capacity(capacity));
    let _a7 = step!("qsa_prompt_kv", context.qsa_prompt_kv());
    let _a8 = step!("original_qsa_resident_scalar_index", context.original_qsa_resident_scalar_index());
    let _a9 = step!("mtp_original_int8 vocabulary guard", Ok::<_, Error>(vocab));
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

    lazy_stage_1(&context, LazyKnobs { capacity, max_t, vocab });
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
            "PREFLIGHT arena layout borrowed={}MiB separately_owned={}MiB source_needed={}MiB \
             shared_region={}MiB ring_slots={}",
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
        eprintln!(
            "PREFLIGHT arena physically_owned={}MiB capacity={}",
            arena.physically_owned_bytes() >> 20,
            arena.capacity()
        );
    }
    eprintln!("PREFLIGHT context allocated={}MiB", context.allocated_bytes() >> 20);
}

#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_30_synthetic_mtp_full_owner() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget()).expect("context");
    let mtp_max_t = env_usize("PROBE_MTP_MAX_T", 6);
    let capacity = env_usize("PROBE_CAPACITY", 1024);
    let vocab = env_usize("PROBE_VOCAB", 248_320);
    let head_kind = env_usize("PROBE_HEAD_KIND", 21) as u32;
    // the serve stack uses coupled = false unless STRATA_SPEC_COUPLED is set; run both layouts
    for coupled in [false, true] {
        eprintln!("PREFLIGHT ==== mtp owner coupled={coupled} max_t={mtp_max_t} capacity={capacity}");
        if let Some((ring, actor)) =
            synthetic_mtp(&context, None, head_kind, MtpShape { max_t: mtp_max_t, capacity, vocab, coupled })
        {
            let _ = step!("actor.close", actor.close());
            let _ = step!("ring.close", ring.close());
        }
        eprintln!("PREFLIGHT context allocated={}MiB", context.allocated_bytes() >> 20);
    }
}

//// One verifier run: projection kinds, shared-expert kinds and the routed expert formats.
type Run = (Vec<u32>, Vec<u32>, Vec<u32>);

fn projection_sets() -> Vec<Vec<u32>> {
    match std::env::var("PROBE_PROJ_SET") {
        Ok(_) => vec![env_list("PROBE_PROJ_SET", "8,8,8,8,8,8,8")],
        Err(_) => env_list("PROBE_PROJ_KINDS", "8").into_iter().map(|k| vec![k; 7]).collect(),
    }
}

/// Adds one run per `;`-separated list of `len` kinds in the environment variable `var`.
fn push_env_runs(runs: &mut Vec<Run>, var: &str, len: usize, make: impl Fn(Vec<u32>) -> Run) {
    if let Ok(list) = std::env::var(var) {
        for item in list.split(';') {
            let kinds: Vec<u32> = item.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if kinds.len() == len {
                runs.push(make(kinds));
            }
        }
    }
}

/// One dimension varies at a time: projections, then expert formats, then shared-expert kinds.
fn probe_runs(shared: &[u32], fmt: &[u32]) -> Vec<Run> {
    let sets = projection_sets();
    let mut runs: Vec<Run> = sets.into_iter().map(|p| (p, shared.to_vec(), fmt.to_vec())).collect();
    let base = runs.first().map(|r| r.0.clone()).unwrap_or_else(|| vec![8; 7]);
    push_env_runs(&mut runs, "PROBE_EXPERT_FMTS", 2, |f| (base.clone(), shared.to_vec(), f));
    push_env_runs(&mut runs, "PROBE_SHARED_SETS", 3, |k| (base.clone(), k, fmt.to_vec()));
    runs
}

/// Records the verifier window graphs over synthetic weights; one run per projection-kind set.
/// `PROBE_PROJ_KINDS` is a list of ggml types applied to all seven projection matrices (default `8`, i.e. Q8_0);
/// the seven kinds can also be given as `PROBE_PROJ_SET=qkv,gate,out,k,v,q,qout`.
#[test]
#[ignore = "GPU bring-up probe; no model"]
fn preflight_40_synthetic_verifier_record_all() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device 0");
    let context = device.create_context(budget()).expect("context");
    let max_t = env_usize("PROBE_VERIFY_MAX_T", 6);
    let cells = env_usize("PROBE_CELLS", 262_144);
    let vocab = env_usize("PROBE_VOCAB", 248_320);
    let head_kind = env_usize("PROBE_HEAD_KIND", 21) as u32;
    let embed_kind = env_usize("PROBE_EMBED_KIND", 21) as u32;
    let shared = env_list("PROBE_SHARED_KINDS", "8,8,8");
    let fmt = env_list("PROBE_EXPERT_FMT", "21,20");
    for (set, shared, fmt) in probe_runs(&shared, &fmt) {
        eprintln!("PREFLIGHT ==== projection kinds {set:?} shared {shared:?} expert fmt {fmt:?}");
        synthetic_verifier(
            &context,
            &set,
            &shared,
            (fmt[0], fmt[1]),
            Sizes { max_t, cells, vocab, head_kind, embed_kind },
        );
        eprintln!("PREFLIGHT context allocated={}MiB", context.allocated_bytes() >> 20);
    }
}
