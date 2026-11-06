//! Root-only, model-free GPU proof of the short-prompt (scalar) draft K/V prefill the serve stack falls back to when the MMQ
//! prefill reports `RegionTooSmall` (prompts under 64 rows). Weights are uninitialised stand-ins of the exact sizes; nothing is
//! compared numerically. Enable with `LELEKA_MTP_SCALAR_SHORT_GPU=yes`.
use super::*;
use crate::{Driver, NativeHeadDispatch, PrefillKvStage, PrefillLayoutOptions};
use std::rc::Rc;

const ENABLE: &str = "LELEKA_MTP_SCALAR_SHORT_GPU";

fn options(capacity: usize) -> PrefillLayoutOptions {
    let cells = 262_144usize;
    PrefillLayoutOptions {
        capacity,
        n_expert: 512,
        qsa_heads: 24,
        qsa_selection: 2051,
        qsa_max_blocks: cells / 4 + 2,
        mmq_any: true,
        mmq_fallback: false,
        mmq_gu_max: 1_408_000,
        mmq_down_max: 921_600,
        max_expert_blob: 2_329_600,
        pinned_share: 1.0,
        stream_all_min: 1024,
        ring_override: None,
        gr_unfused: false,
        bf16x2: false,
        bf16x2_hc: false,
        kv_stage: PrefillKvStage::Int8 { rows: cells * 2, head_dim: 256, without_key: false },
        kv_stage_own: false,
    }
}

#[test]
#[ignore = "Root-only: needs a CUDA device"]
fn short_prompts_record_on_the_drafters_own_scalar_owner_not_on_a_standalone_one() {
    assert_eq!(std::env::var(ENABLE).ok().as_deref(), Some("yes"));
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device");
    let context = device.create_context(6usize << 30).expect("context");
    let (max_t, capacity, vocab) = (6usize, 1024usize, 248_320usize);
    let alloc = |n: usize| context.allocate(n).map(Rc::new).expect("alloc");

    // scalar prefix bank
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
    let roles: [Rc<DeviceBuffer>; 11] = extents.map(alloc);
    let table = alloc(1100 * vocab);
    let descriptor = OriginalMtpEmbedding::native(&table, 21, 1100, vocab).expect("embedding");
    let scalar_bank = Rc::new(
        OriginalMtpRetainedScalarWeights::retain(&context, roles, Rc::clone(&table), &descriptor).expect("scalar bank"),
    );
    let prefix = Rc::new(OriginalMtpRetainedPrefix::from_scalar(Rc::clone(&scalar_bank)).expect("prefix"));
    // full bank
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
    let full_roles: [Rc<DeviceBuffer>; 15] = full_extents.map(alloc);
    let weights = Rc::new(
        OriginalMtpRetainedFullWeights::retain(
            &context,
            prefix,
            full_roles,
            alloc(512 * 1_382_400),
            alloc(1100 * vocab),
            21,
            vocab,
            vocab,
            None,
            NativeHeadDispatch::default(),
        )
        .expect("full bank"),
    );
    let (mut ring, scalar_shared, full) = context
        .original_mtp_shared_layout_with_ring(Rc::clone(&weights), max_t, capacity, false)
        .expect("shared layout");
    let mut drafter = OriginalMtpDrafter::new(full, scalar_shared).expect("drafter");
    let mut standalone = context.original_mtp_scalar_prefill(max_t, capacity).expect("standalone scalar owner");

    let policy = OriginalMtpScalarPolicy {
        gr: OriginalMtpGrVariant::Plain,
        per_group_sync: false,
        kv: DraftKvPolicy::original_int8(1e7f32.powf(-2.0 / 64.0)),
    };
    let mut workspace = context.native_batch_workspace().expect("workspace");
    let mut arena = context.original_prefill_arena(options(capacity)).expect("arena");

    let mut standalone_refused = 0;
    for n in [19usize, 56, 63, 2, 64] {
        let tokens: Vec<i32> = (0..n as i32).map(|i| 1000 + i).collect();
        // both owners start from the empty ring each time
        let prior = ring.empty_snapshot().expect("empty snapshot");
        ring.restore(&mut workspace, &prior).expect("ring reset");
        let rows = arena.begin_rows(n).expect("rows");
        let mut residual = OriginalDeviceResidual::for_probe(rows);
        // the pre-fix wiring: a standalone owner against the paired ring
        let old = standalone.record(
            &mut residual,
            &mut workspace,
            &mut ring,
            &prior,
            &tokens,
            0,
            0,
            Rc::clone(&scalar_bank),
            &policy,
            || false,
        );
        eprintln!("PREFLIGHT short n={n} standalone scalar owner: {:?}", old.as_ref().map(|_| "ok"));
        if matches!(old, Err(Error::InvalidQwenShape)) {
            standalone_refused += 1;
        }
        drop(residual);
        let rows = arena.begin_rows(n).expect("rows");
        let mut residual = OriginalDeviceResidual::for_probe(rows);
        let prior = ring.empty_snapshot().expect("empty snapshot");
        ring.restore(&mut workspace, &prior).expect("ring reset");
        let outcome = drafter
            .record_scalar_prefill(
                &mut residual,
                &mut workspace,
                &mut ring,
                &prior,
                &tokens,
                0,
                0,
                Rc::clone(&scalar_bank),
                &policy,
                || false,
            )
            .unwrap_or_else(|e| panic!("n={n}: the drafter's own scalar owner refused: {e:?}"));
        eprintln!(
            "PREFLIGHT short n={n} drafter scalar owner: {}",
            match outcome {
                DraftKvOutcome::Completed(_) => "completed",
                DraftKvOutcome::Skipped => "skipped",
                DraftKvOutcome::Cancelled => "cancelled",
                DraftKvOutcome::Fallback(_) => "fallback",
            }
        );
        assert!(matches!(outcome, DraftKvOutcome::Completed(_)), "n={n}");
    }
    eprintln!("PREFLIGHT standalone owner refused {standalone_refused} of 5 prompts");
    drop(arena);
    standalone.close().expect("standalone close");
    drafter.close().expect("drafter close");
    ring.close().expect("ring close");
}
