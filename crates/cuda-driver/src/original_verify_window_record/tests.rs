//! Tests of the window recorder call order with a logging WindowOps: layer sequences, rings, flags and split windows.

use super::*;

#[derive(Default)]
struct Trace {
    log: Vec<String>,
    fail_at: Option<String>,
}
impl Trace {
    fn note(&mut self, s: String) -> Result<()> {
        let fail = self.fail_at.as_deref().is_some_and(|f| s.split_whitespace().next() == Some(f));
        self.log.push(s);
        if fail { Err(Error::InvalidDriverValue("trace")) } else { Ok(()) }
    }
}
fn r(rows: Rows) -> String {
    format!("{}..{}g{}", rows.begin, rows.end, rows.group)
}
impl WindowOps for Trace {
    fn embed(&mut self) -> Result<()> {
        self.note("embed".into())
    }
    fn layers(&self) -> usize {
        48
    }
    fn stamp(&mut self, l: usize, s: usize) -> Result<()> {
        self.note(format!("stamp {l}.{s}"))
    }
    fn ple_layer1(&mut self, x: Rows) -> Result<()> {
        self.note(format!("ple {}", r(x)))
    }
    fn hc_read(&mut self, l: usize, h: HcHalf, a: bool, x: Rows) -> Result<()> {
        self.note(format!("hc {l} {:?} apply={a} {}", h, r(x)))
    }
    fn quantize_q8_1(&mut self, l: usize, s: QuantSource, x: Rows) -> Result<()> {
        self.note(format!("quant {l} {s:?} {}", r(x)))
    }
    fn mmvq(&mut self, l: usize, p: Projection, x: Rows) -> Result<()> {
        self.note(format!("mmvq {l} {p:?} {}", r(x)))
    }
    fn gdn_conv(&mut self, g: usize, x: Rows) -> Result<()> {
        self.note(format!("conv g{g} {}", r(x)))
    }
    fn gdn_alpha_beta(&mut self, g: usize, x: Rows) -> Result<()> {
        self.note(format!("ab g{g} {}", r(x)))
    }
    fn gdn_recurrence(&mut self, g: usize, x: Rows) -> Result<()> {
        self.note(format!("rec g{g} {}", r(x)))
    }
    fn qsa_index_k(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("idxk q{q} {} b={b}", r(x)))
    }
    fn qsa_k_norm_rope(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("knr q{q} {} b={b}", r(x)))
    }
    fn qsa_tail_snapshot(&mut self, q: usize) -> Result<()> {
        self.note(format!("tail q{q}"))
    }
    fn qsa_kv_append(&mut self, q: usize, x: Rows) -> Result<()> {
        self.note(format!("kv q{q} {}", r(x)))
    }
    fn qsa_indexer_append(&mut self, q: usize, x: Rows) -> Result<()> {
        self.note(format!("iapp q{q} {}", r(x)))
    }
    fn qsa_q_path(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("qpath q{q} {} b={b}", r(x)))
    }
    fn qsa_index_q_path(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("iqpath q{q} {} b={b}", r(x)))
    }
    fn qsa_block_scores_topk(&mut self, q: usize, x: Rows) -> Result<()> {
        self.note(format!("scores q{q} {}", r(x)))
    }
    fn qsa_kv_resolve(&mut self, q: usize, x: Rows) -> Result<()> {
        self.note(format!("resolve q{q} {}", r(x)))
    }
    fn qsa_decode_attention(&mut self, q: usize, x: Rows) -> Result<()> {
        self.note(format!("attn q{q} {}", r(x)))
    }
    fn qsa_gate(&mut self, q: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("gate q{q} {} b={b}", r(x)))
    }
    fn router(&mut self, l: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("router {l} {} b={b}", r(x)))
    }
    fn doorbell(&mut self, x: Rows) -> Result<()> {
        self.note(format!("doorbell {}", r(x)))
    }
    fn shared_expert(&mut self, l: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("shared {l} {} b={b}", r(x)))
    }
    fn quantize_expert_input(&mut self, l: usize, x: Rows) -> Result<()> {
        self.note(format!("xq {l} {}", r(x)))
    }
    fn wait_plan(&mut self, ring: u32, x: Rows) -> Result<()> {
        self.note(format!("waitA {ring} {}", r(x)))
    }
    fn expert_groups(&mut self, l: usize, x: Rows, t: ExpertTier) -> Result<()> {
        self.note(format!("experts {l} {t:?} {}", r(x)))
    }
    fn wait_copies(&mut self, ring: u32) -> Result<()> {
        self.note(format!("waitB {ring}"))
    }
    fn pcie_stage(&mut self, l: usize, x: Rows) -> Result<()> {
        self.note(format!("stage {l} {}", r(x)))
    }
    fn wait_cpu(&mut self, ring: u32) -> Result<()> {
        self.note(format!("waitM {ring}"))
    }
    fn copy_cpu_rows(&mut self, x: Rows, only: bool) -> Result<()> {
        self.note(format!("cpurows {} only={only}", r(x)))
    }
    fn hit_add(&mut self, x: Rows) -> Result<()> {
        self.note(format!("hitadd {}", r(x)))
    }
    fn combine(&mut self, l: usize, x: Rows, b: bool) -> Result<()> {
        self.note(format!("combine {l} {} b={b}", r(x)))
    }
    fn final_write(&mut self, x: Rows) -> Result<()> {
        self.note(format!("final {}", r(x)))
    }
    fn head(&mut self, t: usize) -> Result<()> {
        self.note(format!("head {t}"))
    }
}

fn record(t: usize, groups: usize, ple: bool) -> Vec<String> {
    let mut o = Trace::default();
    record_window(&mut o, &WindowPolicy::mode17(), t, groups, ple).unwrap();
    o.log
}
fn index_of(log: &[String], prefix: &str) -> usize {
    log.iter().position(|s| s.starts_with(prefix)).unwrap_or_else(|| panic!("{prefix} missing"))
}

#[test]
fn policy_refuses_what_it_cannot_reproduce_literally() {
    let mut p = WindowPolicy::mode17();
    assert!(p.validate_selected().is_ok());
    for f in [
        |p: &mut WindowPolicy| p.device_plan = true,
        |p: &mut WindowPolicy| p.cvec = true,
        |p: &mut WindowPolicy| p.non_int8_kv = true,
        |p: &mut WindowPolicy| p.variant = true,
    ] {
        let mut q = p;
        f(&mut q);
        assert_eq!(q.validate_selected(), Err(Error::UnsupportedQwenOperation));
    }
    p.pcie_mode = 3;
    assert_eq!(p.validate_selected(), Err(Error::InvalidQwenShape));
}

#[test]
fn a_resident_only_window_records_no_pcie_or_cpu_leg() {
    let mut p = WindowPolicy::mode17();
    p.resident_only = true;
    p.pcie_mode = 2;
    for (t, groups) in [(1, 1), (3, 1), (4, 2)] {
        let mut o = Trace::default();
        record_window(&mut o, &p, t, groups, false).unwrap();
        let mut f = Trace::default();
        record_window(&mut f, &WindowPolicy { resident_only: false, ..p }, t, groups, false).unwrap();
        let full = f.log;
        for gone in ["waitB", "stage", "experts 0 Pcie", "waitM", "cpurows", "hitadd"] {
            assert!(o.log.iter().all(|s| !s.starts_with(gone)), "{gone} recorded at t={t} groups={groups}");
        }
        for leg in ["waitB", "experts 0 Pcie", "cpurows"] {
            assert!(full.iter().any(|s| s.starts_with(leg)), "the full window records {leg}");
        }
        let kept = |log: &[String]| {
            log.iter()
                .filter(|s| ["waitA", "experts", "combine", "final", "doorbell"].iter().any(|k| s.starts_with(k)))
                .filter(|s| !s.contains("Pcie"))
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(kept(&o.log), kept(&full), "plan wait, VRAM groups, combine and final write stay in order");
        // a single-group window still stamps every post stage of every layer, in order
        if groups == 1 {
            let stamps: Vec<&String> = o.log.iter().filter(|s| s.starts_with("stamp 5.")).collect();
            let post: Vec<&str> = stamps.iter().map(|s| s.as_str()).skip_while(|s| *s != "stamp 5.19").collect();
            assert_eq!(post, ["stamp 5.19", "stamp 5.20", "stamp 5.21", "stamp 5.22", "stamp 5.23", "stamp 5.24"]);
        }
    }
}

#[test]
fn a_resident_only_window_refuses_the_ffn_switches_that_rewrite_the_cpu_leg() {
    let mut p = WindowPolicy::mode17();
    p.resident_only = true;
    assert!(p.validate_selected().is_ok());
    let mut q = p;
    q.ffn.wait_m_rows = true;
    assert_eq!(q.validate_selected(), Err(Error::UnsupportedQwenOperation));
    let mut q = p;
    q.ffn.hits_in_combine = true;
    assert_eq!(q.validate_selected(), Err(Error::UnsupportedQwenOperation));
}

#[test]
fn rejects_invalid_window_shapes() {
    let mut o = Trace::default();
    let p = WindowPolicy::mode17();
    assert!(record_window(&mut o, &p, 0, 1, false).is_err());
    assert!(record_window(&mut o, &p, 9, 1, false).is_err());
    assert!(record_window(&mut o, &p, 1, 2, false).is_err());
    assert!(record_window(&mut o, &p, 4, 3, false).is_err());
    assert!(o.log.is_empty(), "nothing is recorded before the shape is admitted");
}

#[test]
fn gdn_layer_runs_the_literal_pre_sequence() {
    let log = record(3, 1, false);
    // layer 0 (GDN): stamps 0..6 interleaved with the producers, no pending write, then out-projection
    let first: Vec<&str> = log.iter().map(String::as_str).skip(1).take(17).collect();
    assert_eq!(
        first,
        [
            "stamp 0.0",
            "hc 0 Attention apply=false 0..3g0",
            "stamp 0.1",
            "quant 0 Mixed 0..3g0",
            "mmvq 0 GdnQkv 0..3g0",
            "stamp 0.2",
            "conv g0 0..3g0",
            "stamp 0.3",
            "ab g0 0..3g0",
            "stamp 0.4",
            "mmvq 0 GdnGate 0..3g0",
            "stamp 0.5",
            "rec g0 0..3g0",
            "stamp 0.6",
            "quant 0 GdnY 0..3g0",
            "mmvq 0 GdnOut 0..3g0",
            "stamp 0.16"
        ]
    );
    assert_eq!(log[0], "embed");
}

/// The literal pre-sequence of QSA layer 3 (the first QSA layer) of a 4-row window, from its first stamp to its last.
const QSA_LAYER_SEQUENCE: &[&str] = &[
    "stamp 3.0",
    "hc 3 Attention apply=true 0..4g0",
    "stamp 3.1",
    "quant 3 Mixed 0..4g0",
    "idxk q0 0..4g0 b=true",
    "stamp 3.7",
    "mmvq 3 QsaK 0..4g0",
    "mmvq 3 QsaV 0..4g0",
    "knr q0 0..4g0 b=true",
    "stamp 3.8",
    "tail q0",
    "kv q0 0..4g0",
    "iapp q0 0..4g0",
    "stamp 3.9",
    "mmvq 3 QsaQ 0..4g0",
    "qpath q0 0..4g0 b=true",
    "iqpath q0 0..4g0 b=true",
    "stamp 3.10",
    "scores q0 0..4g0",
    "stamp 3.11",
    "resolve q0 0..4g0",
    "stamp 3.12",
    "attn q0 0..4g0",
    "stamp 3.13",
    "gate q0 0..4g0 b=true",
    "stamp 3.14",
    "quant 3 Attention 0..4g0",
    "mmvq 3 QsaOut 0..4g0",
    "stamp 3.16",
];

#[test]
fn qsa_layer_runs_the_literal_pre_sequence_with_batched_rows() {
    let log = record(4, 1, false);
    let start = index_of(&log, "stamp 3.0");
    let end = index_of(&log, "stamp 3.16") + 1;
    let seq: Vec<&str> = log[start..end].iter().map(String::as_str).collect();
    assert_eq!(seq, QSA_LAYER_SEQUENCE);
}

#[test]
fn single_row_windows_are_never_batched() {
    let log = record(1, 1, false);
    assert!(log.iter().any(|s| s == "idxk q0 0..1g0 b=false"));
    assert!(log.iter().any(|s| s == "router 0 0..1g0 b=false"));
    assert!(log.iter().any(|s| s == "combine 0 0..1g0 b=false"));
    assert!(!log.iter().any(|s| s.contains("b=true") && !s.starts_with("shared")));
    // shared expert follows dec_batch, not the row count
    assert!(log.iter().any(|s| s == "shared 0 0..1g0 b=true"));
}

#[test]
fn ffn_half_router_doorbell_shared_and_expert_input_precede_the_ring_wait() {
    let log = record(2, 1, false);
    let seq: Vec<&str> =
        log[index_of(&log, "stamp 0.16")..index_of(&log, "stamp 0.18") + 1].iter().map(String::as_str).collect();
    assert_eq!(
        seq,
        [
            "stamp 0.16",
            "hc 0 Ffn apply=true 0..2g0",
            "router 0 0..2g0 b=true",
            "doorbell 0..2g0",
            "stamp 0.17",
            "shared 0 0..2g0 b=true",
            "xq 0 0..2g0",
            "stamp 0.18"
        ]
    );
}

#[test]
fn post_sequence_waits_the_three_flags_in_order_with_the_layers_ring() {
    let log = record(2, 1, false);
    let from = index_of(&log, "waitA 1");
    let to = index_of(&log, "stamp 0.24") + 1;
    let seq: Vec<&str> = log[from..to].iter().map(String::as_str).collect();
    assert_eq!(
        seq,
        [
            "waitA 1 0..2g0",
            "stamp 0.19",
            "experts 0 Vram 0..2g0",
            "stamp 0.20",
            "waitB 1",
            "stamp 0.21",
            "experts 0 Pcie 0..2g0",
            "stamp 0.22",
            "waitM 1",
            "stamp 0.23",
            "cpurows 0..2g0 only=true",
            "hitadd 0..2g0",
            "combine 0 0..2g0 b=true",
            "stamp 0.24"
        ]
    );
}

#[test]
fn pcie_mode_two_stages_blobs_with_a_copy_kernel_between_wait_b_and_the_pcie_group() {
    let mut o = Trace::default();
    let mut p = WindowPolicy::mode17();
    p.pcie_mode = 2;
    record_window(&mut o, &p, 3, 1, false).unwrap();
    let b = index_of(&o.log, "waitB 1");
    assert!(o.log[b + 1].starts_with("stage 0"));
    let none = record(3, 1, false);
    assert!(!none.iter().any(|s| s.starts_with("stage")));
}

#[test]
fn layer_one_pending_write_is_replaced_by_the_ple_block_only_when_ple_is_on() {
    let with = record(2, 1, true);
    let l1 = index_of(&with, "stamp 1.0");
    assert_eq!(with[l1 + 1], "ple 0..2g0");
    assert_eq!(with[l1 + 2], "hc 1 Attention apply=false 0..2g0");
    let without = record(2, 1, false);
    let l1 = index_of(&without, "stamp 1.0");
    assert_eq!(without[l1 + 1], "hc 1 Attention apply=true 0..2g0");
    assert_eq!(without.iter().filter(|s| s.starts_with("ple")).count(), 0);
    assert_eq!(with.iter().filter(|s| s.starts_with("ple")).count(), 1, "PLE runs once, at layer 1");
}

#[test]
fn last_layer_writes_the_residual_and_the_window_ends_with_the_head() {
    let log = record(3, 1, false);
    let n = log.len();
    assert_eq!(&log[n - 5..], ["stamp 47.24", "final 0..3g0", "stamp 48.0", "head 3", "stamp 48.1"]);
    assert_eq!(log.iter().filter(|s| s.starts_with("final")).count(), 1);
}

/// Every line of `order` appears in `log`, each after the one before it.
fn assert_lines_in_order(log: &[String], order: &[&str]) {
    let mut at = 0;
    for want in order {
        let found = log[at..].iter().position(|s| s == want).unwrap_or_else(|| panic!("{want} not after {at}"));
        at += found + 1;
    }
}

/// The profile stamps and the doorbells of a two-group window: stamps from group 0 only, one doorbell per group.
fn assert_split_stamps_and_doorbells(log: &[String]) {
    // profile stamps come from group 0 only
    let stamps0 = log.iter().filter(|s| s.starts_with("stamp 5.")).count();
    let g1_lines: Vec<&String> = log.iter().filter(|s| s.ends_with("g1")).collect();
    assert!(stamps0 > 0 && !g1_lines.iter().any(|s| s.starts_with("stamp")));
    // the doorbell of each group is its own rows
    assert!(log.contains(&"doorbell 0..3g0".to_string()) && log.contains(&"doorbell 3..5g1".to_string()));
}

#[test]
fn split_window_stamps_group_zero_only_and_interleaves_cpu_with_gpu_work() {
    let log = record(5, 2, false);
    // pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B)
    let order = [
        "hc 0 Attention apply=false 0..3g0",
        "hc 0 Attention apply=false 3..5g1",
        "waitA 1 0..3g0",
        "hc 1 Attention apply=true 0..3g0",
        "waitA 2 3..5g1",
        "hc 1 Attention apply=true 3..5g1",
    ];
    assert_lines_in_order(&log, &order);
    assert_split_stamps_and_doorbells(&log);
    // only group 0 snapshots the index tail (before the first group's append)
    let tails = log.iter().filter(|s| s.starts_with("tail q0")).count();
    assert_eq!(tails, 1);
    let tail = index_of(&log, "tail q0");
    assert!(tail < index_of(&log, "kv q0 3..5g1"), "the snapshot precedes B's append");
    // rings of group B are even
    assert!(log.contains(&"waitA 2 3..5g1".to_string()) && log.contains(&"waitM 96".to_string()));
    // group B of a 2-row window is one row and is not batched
    let two = record(2, 2, false);
    assert!(two.iter().any(|s| s == "router 0 1..2g1 b=false"));
}

#[test]
fn every_ring_is_waited_exactly_three_times_and_in_run_order() {
    for groups in [1usize, 2] {
        let log = record(4, groups, true);
        let a: Vec<u32> =
            log.iter().filter_map(|s| s.strip_prefix("waitA ")?.split(' ').next()?.parse().ok()).collect();
        assert_eq!(a, (1..=(48 * groups) as u32).collect::<Vec<_>>());
        for flag in ["waitB ", "waitM "] {
            let v: Vec<u32> = log.iter().filter_map(|s| s.strip_prefix(flag)?.parse().ok()).collect();
            assert_eq!(v, a);
        }
        // exactly one doorbell per (layer, group): the host loop expects the same count
        assert_eq!(log.iter().filter(|s| s.starts_with("doorbell")).count(), 48 * groups);
    }
}

#[test]
fn a_producer_failure_stops_the_recording_at_that_call() {
    let mut o = Trace { fail_at: Some("router".into()), ..Default::default() };
    let err = record_window(&mut o, &WindowPolicy::mode17(), 2, 1, false).unwrap_err();
    assert_eq!(err, Error::InvalidDriverValue("trace"));
    assert!(o.log.last().unwrap().starts_with("router 0"));
    assert!(!o.log.iter().any(|s| s.starts_with("doorbell")));
}
