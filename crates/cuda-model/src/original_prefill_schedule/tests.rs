//! Tests that pin the prefill schedule: the traces, PLE read-ahead and fuse rule match golden values from the original;
//! ring slot sizing and chunk hand-off follow its rules, and the checker rejects unsafe or malformed schedules.

use super::*;
use serde_json::Value;

const GOLDEN: &str = driver_source!("oracle/fixtures/prefill_schedule_golden.json");

fn golden() -> Value {
    serde_json::from_str(GOLDEN).expect("golden fixture parses")
}
fn u(v: &Value) -> usize {
    v.as_u64().expect("number") as usize
}

#[test]
fn golden_expert_stream_traces_match_the_extracted_original() {
    let g = golden();
    let scenarios = g["ring"].as_array().unwrap();
    assert!(scenarios.len() >= 7);
    for sc in scenarios {
        let name = sc["name"].as_str().unwrap();
        let planner = plan_golden_scenario(sc, name);
        assert_trace_and_statistics_match(sc, name, &planner);
        let report = check_trace(&planner.ops).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(report.copies, planner.stats.experts_streamed, "{name}");
        assert_eq!(report.releases, report.copies, "{name}: every copy released once");
    }
}

fn golden_orders(p: &Value) -> Vec<Vec<usize>> {
    p["orders"].as_array().unwrap().iter().map(|o| o.as_array().unwrap().iter().map(u).collect()).collect()
}

fn golden_stream_config(p: &Value) -> StreamConfig {
    StreamConfig {
        ring: u(&p["ring"]),
        stager_ring: u(&p["stager_ring"]),
        rows: u(&p["rows"]),
        stream_all_min: STREAM_ALL_MIN_DEFAULT,
    }
}

fn plan_golden_scenario(sc: &Value, name: &str) -> Planner {
    let p = &sc["p"];
    let (n_layers, n_expert, lb, le) = (u(&p["n_layers"]), u(&p["n_expert"]), u(&p["lb"]), u(&p["le"]));
    let (res_mod, res_rem) = (u(&p["resident_mod"]), u(&p["resident_rem"]));
    let (pin_mod, tr_mod) = (u(&p["pinned_mod"]), u(&p["transient_mod"]));
    let resident = move |_l: usize, e: usize| res_mod != 0 && e % res_mod == res_rem;
    let pinned = move |_l: usize, e: usize| pin_mod != 0 && e.is_multiple_of(pin_mod);
    let transient = move |l: usize, e: usize| {
        !(pin_mod != 0 && e.is_multiple_of(pin_mod)) && tr_mod != 0 && (e + l).is_multiple_of(tr_mod)
    };
    let view = SourceView {
        n_layers,
        n_expert,
        cache_present: u(&p["cache_present"]) != 0,
        resident: &resident,
        pinned: &pinned,
        transient: &transient,
    };
    let orders = golden_orders(p);
    let cfg = golden_stream_config(p);
    let mut planner = Planner::new();
    for chunk in 0..u(&p["chunks"]) {
        planner
            .plan_chunk(chunk, ChunkStreaming { cfg: &cfg, src: &view }, lb..le, &orders)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
    planner
}

fn assert_trace_and_statistics_match(sc: &Value, name: &str, planner: &Planner) {
    let want: Vec<&str> = sc["ops"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let got: Vec<String> = planner.ops.iter().map(ToString::to_string).collect();
    for (i, (w, gt)) in want.iter().zip(&got).enumerate() {
        assert_eq!(w, gt, "{name}: first difference at op {i}");
    }
    assert_eq!(want.len(), got.len(), "{name}: trace length");
    let stats = sc["stats"].as_array().unwrap();
    assert_eq!(
        [planner.stats.experts_dma, planner.stats.experts_streamed, planner.stats.experts_resident],
        [u(&stats[0]), u(&stats[1]), u(&stats[2])],
        "{name}: statistics"
    );
}

#[test]
fn golden_ple_read_ahead_matches_the_extracted_original() {
    for sc in golden()["ple"].as_array().unwrap() {
        let name = sc["name"].as_str().unwrap();
        let params = sc["ple"].as_array().unwrap();
        let (n, chunk, gpu) = (u(&params[0]), u(&params[1]), u(&params[2]) != 0);
        let mut machine = PleReadAhead::new(gpu);
        let mut got = Vec::new();
        for (c0, _t, _p0) in chunks(n, chunk, 0) {
            got.push(format!("H ple_chunk {c0}"));
            got.extend(machine.chunk(c0, n, chunk).iter().map(ToString::to_string));
        }
        let want: Vec<&str> = sc["ops"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(want, got.iter().map(String::as_str).collect::<Vec<_>>(), "{name}");
    }
}

#[test]
fn golden_fuse_rule_matches_the_extracted_original() {
    let g = golden();
    let table = g["fuse"].as_array().unwrap();
    assert!(table.len() > 100);
    let mut fused = 0;
    for row in table {
        let r: Vec<usize> = row.as_array().unwrap().iter().map(u).collect();
        let (le, ple_on, unfused, cvec, l, half, want) = (r[0], r[1] != 0, r[2] != 0, r[3] != 0, r[4], r[5], r[6] != 0);
        assert_eq!(
            fuse_after_half(l, half, le, FuseFlags { ple_on, gr_unfused: unfused, cvec_covers: cvec }),
            want,
            "{r:?}"
        );
        fused += usize::from(want);
    }
    assert!(fused > 0 && fused < table.len());
    // the Rust executor's selection: `fused && index != 0 && index != 47` for the FFN half, always for the attention
    // half
    for l in 0..48 {
        assert!(fuse_after_half(l, 0, 48, FuseFlags { ple_on: true, gr_unfused: false, cvec_covers: false }));
        assert_eq!(
            fuse_after_half(l, 1, 48, FuseFlags { ple_on: true, gr_unfused: false, cvec_covers: false }),
            l != 0 && l != 47,
            "layer {l}"
        );
    }
}

#[test]
fn ring_slots_is_the_original_rule() {
    let d = RingPolicy::default();
    assert_eq!(ring_slots(1024, &d), 384);
    assert_eq!(ring_slots(8192, &d), 384);
    assert_eq!(ring_slots(1023, &d), STAGE);
    assert_eq!(ring_slots(256, &d), STAGE);
    // a third of the experts unpinned: the 96-slot ring
    assert_eq!(ring_slots(4096, &RingPolicy { pinned_share: 0.5, ..d }), 96);
    assert_eq!(ring_slots(4096, &RingPolicy { pinned_share: 0.9, ..d }), 384);
    // the layer split's override (#340)
    assert_eq!(ring_slots(4096, &RingPolicy { ring_override: 200, ..d }), 200);
    assert_eq!(
        ring_slots(4096, &RingPolicy { ring_override: 4, ..d }),
        16,
        "the setter's value is clamped, not honoured as STAGE"
    );
    assert_eq!(ring_slots(4096, &RingPolicy { ring_override: 9999, ..d }), RING_MAX);
    // STRATA_PREFILL_RING wins, and exactly STAGE selects routed-only staging for any chunk size
    assert_eq!(ring_slots(4096, &RingPolicy { env_ring: Some(100), ring_override: 200, ..d }), 100);
    assert_eq!(ring_slots(4096, &RingPolicy { env_ring: Some(8), ..d }), STAGE);
    assert_eq!(ring_slots(4096, &RingPolicy { env_ring: Some(0), ..d }), 16);
    assert_eq!(ring_slots(4096, &RingPolicy { env_ring: Some(-5), ..d }), 16);
    // STRATA_PREFILL_STREAM_MIN moves the threshold
    assert_eq!(ring_slots(512, &RingPolicy { stream_all_min: 512, ..d }), 384);
    assert_eq!(ring_slots(511, &RingPolicy { stream_all_min: 512, ..d }), STAGE);
}

#[test]
fn chunk_loop_covers_the_prompt_in_order() {
    assert_eq!(chunks(10, 4, 100), vec![(0, 4, 100), (4, 4, 104), (8, 2, 108)]);
    assert_eq!(chunks(8, 4, 0), vec![(0, 4, 0), (4, 4, 4)]);
    assert!(chunks(0, 4, 0).is_empty());
    let all = chunks(8193, 8192, 5);
    assert_eq!(all.iter().map(|c| c.1).sum::<usize>(), 8193);
    assert_eq!(all[1], (8192, 1, 8197));
}

#[test]
fn handoff_double_buffer_alternates_and_joins_one_run_behind() {
    let mut h = Handoff::default();
    let steps: Vec<_> = (0..4).map(|_| h.end_of_chunk()).collect();
    assert_eq!(steps.iter().map(|s| s.buffer).collect::<Vec<_>>(), vec![0, 1, 0, 1]);
    assert_eq!(steps.iter().map(|s| s.join_previous).collect::<Vec<_>>(), vec![false, true, true, true]);
    assert!(h.finish());
    assert!(!h.finish());
}

#[test]
fn stream_sequence_orders_layers_then_experts_and_skips_resident() {
    let resident = |l: usize, e: usize| (l + e).is_multiple_of(3);
    let pinned = |_l: usize, e: usize| e.is_multiple_of(2);
    let transient = |_l: usize, e: usize| e == 5;
    let view = SourceView {
        n_layers: 5,
        n_expert: 8,
        cache_present: true,
        resident: &resident,
        pinned: &pinned,
        transient: &transient,
    };
    let seq = StreamSequence::build(&view, 1, 3);
    assert_eq!(seq.seq_start.len(), 6);
    assert_eq!(seq.seq_start[0], 0);
    assert_eq!(seq.seq_start[1], 0);
    assert_eq!(seq.seq_start[3], seq.entries.len());
    assert_eq!(seq.seq_start[5], seq.entries.len());
    assert!(seq.entries.windows(2).all(|w| (w[0].layer, w[0].expert) < (w[1].layer, w[1].expert)));
    assert!(seq.entries.iter().all(|e| !resident(e.layer, e.expert)));
    // jobs only for unpinned entries; transient flagged
    assert!(seq.entries.iter().all(|e| e.job.is_some() == (e.expert % 2 == 1)));
    assert!(seq.jobs.contains(&JobKind::Transient(1, 5)) || seq.jobs.contains(&JobKind::Transient(2, 5)));
    // without a residency table nothing is skipped
    let view = SourceView { cache_present: false, ..view };
    assert_eq!(StreamSequence::build(&view, 0, 5).entries.len(), 40);
}

/// A safe trace: two layers of forty pinned experts through a ring of sixteen slots.
fn safe_trace() -> Vec<SchedOp> {
    let none = |_: usize, _: usize| false;
    let pinned = |_: usize, _: usize| true;
    let view = SourceView {
        n_layers: 2,
        n_expert: 40,
        cache_present: false,
        resident: &none,
        pinned: &pinned,
        transient: &none,
    };
    let cfg = StreamConfig { ring: 16, stager_ring: 16, rows: 2048, stream_all_min: 1024 };
    let orders = vec![(0..40).collect::<Vec<_>>(), (0..40).collect::<Vec<_>>()];
    let mut planner = Planner::new();
    planner.plan_chunk(0, ChunkStreaming { cfg: &cfg, src: &view }, 0..2, &orders).unwrap();
    planner.ops.clone()
}

fn assert_dropped_waits_are_caught(good: &[SchedOp]) {
    // 1. drop the copy stream's wait on the previous occupant
    let first_wait = good.iter().position(|o| matches!(o, SchedOp::CopyWaitUsed(_))).unwrap();
    let mut bad = good.to_vec();
    bad.remove(first_wait);
    assert!(check_trace(&bad).unwrap_err().contains("did not wait"));
    // 2. drop the compute stream's wait on the copy
    let w = good.iter().position(|o| matches!(o, SchedOp::ComputeWaitCopied(_))).unwrap();
    let mut bad = good.to_vec();
    bad.remove(w);
    assert!(check_trace(&bad).unwrap_err().contains("did not wait"));
}

/// 3. Issue one entry too early (before the slot's occupant is released): move the first overwrite's H2D up.
fn assert_early_issue_is_caught(good: &[SchedOp]) {
    let h = good.iter().enumerate().filter(|(_, o)| matches!(o, SchedOp::H2d { .. })).nth(16).unwrap().0;
    let mut bad = good.to_vec();
    let moved: Vec<_> = bad.drain(h - 1..h + 2).collect(); // wait, h2d, record copied
    let at = bad.iter().position(|o| matches!(o, SchedOp::Layer(0))).unwrap() + 1;
    for (k, op) in moved.into_iter().enumerate() {
        bad.insert(at + k, op);
    }
    assert!(check_trace(&bad).is_err());
}

#[test]
fn the_checker_rejects_unsafe_schedules() {
    // build a safe trace, then break it three ways
    let good = safe_trace();
    assert!(check_trace(&good).is_ok());
    assert_dropped_waits_are_caught(&good);
    assert_early_issue_is_caught(&good);
    // 4. a final unreleased copy
    let mut bad = good;
    let last_release = bad.iter().rposition(|o| matches!(o, SchedOp::RecordUsed(_))).unwrap();
    bad.remove(last_release);
    assert!(check_trace(&bad).unwrap_err().contains("unreleased"));
}

#[test]
fn staged_path_never_uses_more_than_eight_slots_and_keeps_the_lookahead() {
    let none = |_: usize, _: usize| false;
    let pinned = |_: usize, e: usize| e.is_multiple_of(2);
    let view = SourceView {
        n_layers: 3,
        n_expert: 64,
        cache_present: false,
        resident: &none,
        pinned: &pinned,
        transient: &none,
    };
    // ring 384 but only 100 rows: below stream_all_min, so the staged walk runs
    let cfg = StreamConfig { ring: 384, stager_ring: 16, rows: 100, stream_all_min: 1024 };
    let order: Vec<usize> = (0..64).collect();
    let mut planner = Planner::new();
    planner.plan_chunk(0, ChunkStreaming { cfg: &cfg, src: &view }, 0..3, &vec![order.clone(); 3]).unwrap();
    assert!(planner.ops.iter().all(|o| match o {
        SchedOp::H2d { slot, .. } | SchedOp::RecordCopied(slot) | SchedOp::ComputeWaitCopied(slot) => *slot < STAGE,
        _ => true,
    }));
    check_trace(&planner.ops).unwrap();
    // the first compute of a layer happens only after STAGE experts were staged ahead (lookahead 7 + the expert)
    let layer0 = planner.ops.iter().position(|o| matches!(o, SchedOp::Layer(0))).unwrap();
    let first_compute = planner.ops[layer0..].iter().position(|o| matches!(o, SchedOp::Compute { .. })).unwrap();
    let copies_before =
        planner.ops[layer0..layer0 + first_compute].iter().filter(|o| matches!(o, SchedOp::RecordCopied(_))).count();
    assert_eq!(copies_before, STAGE);
}

#[test]
fn rejects_unsorted_or_out_of_range_routing() {
    let none = |_: usize, _: usize| false;
    let view =
        SourceView { n_layers: 1, n_expert: 4, cache_present: false, resident: &none, pinned: &none, transient: &none };
    let cfg = StreamConfig { ring: 8, stager_ring: 16, rows: 10, stream_all_min: 1024 };
    assert_eq!(
        Planner::new().plan_chunk(0, ChunkStreaming { cfg: &cfg, src: &view }, 0..1, &[vec![2, 1]]),
        Err(PlanError::OrderNotAscending)
    );
    assert_eq!(
        Planner::new().plan_chunk(0, ChunkStreaming { cfg: &cfg, src: &view }, 0..1, &[vec![0, 4]]),
        Err(PlanError::RoutedIdOutOfRange)
    );
    let big = StreamConfig { ring: 513, ..cfg };
    assert_eq!(
        Planner::new().plan_chunk(0, ChunkStreaming { cfg: &big, src: &view }, 0..1, &[vec![]]),
        Err(PlanError::RingTooLarge)
    );
}
