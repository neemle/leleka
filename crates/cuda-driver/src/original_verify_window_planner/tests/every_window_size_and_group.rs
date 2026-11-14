//! Tests of tests by topic (moved out of the test file by STRA-338):
//! every_window_size_and_group_split_plans_without_error,
//! a_gdn_layer_records_verify_cpp_order_with_the_sealed_kernels,
//! a_qsa_layer_records_the_kv_chain_between_the_projections, post_records_vram_then_pcie_experts_hit_add_and_combine
//! ....

use super::{
    PlanOps, Planner, WindowPolicy, geometry_and_fake, names, record, record_window, section, sm120, test_geometry,
};

#[test]
fn every_window_size_and_group_split_plans_without_error() {
    for groups in [1usize, 2] {
        for t in 1..=8usize {
            if groups == 2 && t < 2 {
                continue;
            }
            for ple in [false, true] {
                // the 8-row xq/qfull/kcur ... spans and every arena bound hold for the whole 48-layer window
                let log = record(t, groups, ple);
                assert_eq!(log.iter().filter(|s| *s == "doorbell").count(), 48 * groups);
                assert_eq!(log.iter().filter(|s| s.as_str() == "head_tail").count(), 1);
                assert_eq!(log.iter().filter(|s| s.starts_with("<ple")).count(), if ple { t } else { 0 });
            }
        }
    }
}

/// Index of the first record named `needle`; a missing record fails the test.
fn position_of(k: &[&str], needle: &str) -> usize {
    k.iter().position(|s| *s == needle).unwrap_or_else(|| panic!("{needle} missing in {k:?}"))
}

/// The records of a GDN layer's first half come in the order of verify.cpp: hc read, projections, ring, experts.
fn assert_gdn_layer_order(k: &[&str]) {
    let pos = |needle: &str| position_of(k, needle);
    assert!(pos("<hc Attention apply=false") < pos("mtp_scalar_gr_split"));
    assert!(
        pos("mtp_scalar_gr_split") < pos("mtp_scalar_gr_staged")
            && pos("mtp_scalar_gr_staged") < pos("mtp_scalar_gr_up")
    );
    assert!(pos("hc Attention apply=false>") < pos("<quant Mixed"));
    assert!(pos("<quant Mixed") < pos("<mmvq GdnQkv") && pos("<mmvq GdnQkv") < pos("gdn_conv g0 0..3"));
    assert!(pos("gdn_conv g0 0..3") < pos("gdn_ab g0") && pos("gdn_ab g0") < pos("<mmvq GdnGate"));
    assert!(pos("<mmvq GdnGate") < pos("gdn_rec g0") && pos("gdn_rec g0") < pos("<quant GdnY"));
    assert!(pos("<quant GdnY") < pos("<mmvq GdnOut") && pos("<mmvq GdnOut") < pos("<hc Ffn apply=true"));
    // the three-row router is the batched pair, then the doorbell, then the shared expert and the expert input
    assert!(pos("<hc Ffn apply=true") < pos("<router") && pos("<router") < pos("doorbell"));
    assert!(pos("doorbell") < pos("<shared") && pos("<shared") < pos("<xq"));
}

#[test]
fn a_gdn_layer_records_verify_cpp_order_with_the_sealed_kernels() {
    let log = record(3, 1, false);
    // layer 0 up to the ring: hc read (staged variant: split norm, staged down, up), q8_1 + qkv, conv, alpha/beta,
    // z projection, recurrence, y quantization + out projection, FFN hc read, router, doorbell, shared expert
    let pre = section(&log, "stamp 0.0", "stamp 0.18");
    let k = names(pre);
    assert_gdn_layer_order(&k);
    let router = section(&log, "<router", "router>");
    assert_eq!(names(router).iter().filter(|s| s.contains("mmvf_multi_kernel") || **s == "mtp_full_route").count(), 2);
    // the projections are the native MMVQ of the bound weight types at three rows
    assert!(k.contains(&"head_n14_t3_large") && k.contains(&"head_n8_t3_large") && k.contains(&"head_n12_t3_large"));
    // layer 1's attention read folds the pending write (apply=true), layer 0's did not
    assert!(log.iter().any(|s| s == "<hc Attention apply=true"));
    assert!(!pre.iter().any(|s| s == "<hc Attention apply=true"));
}

#[test]
fn a_qsa_layer_records_the_kv_chain_between_the_projections() {
    let log = record(4, 1, false);
    let layer = section(&log, "stamp 3.0", "stamp 3.16");
    let k = names(layer);
    assert_qsa_kv_chain_order(&k);
    // four rows are batched: one index-k multi gemv, one mmvq per projection at four columns
    assert!(k.iter().any(|s| s.contains("mmvf_multi_kernel")));
    assert!(k.contains(&"head_n12_t4_large") && k.contains(&"head_n14_t4_large"));
    assert!(k.contains(&"verify_window_qsa_gate"));
    assert!(k.contains(&"leleka_qsa_decode_chunk") && k.contains(&"leleka_qsa_decode_merge"));
    // the single-row window keeps the per-token (unbatched) kernels
    let one = record(1, 1, false);
    let one_k = names(section(&one, "stamp 3.0", "stamp 3.16"));
    assert!(one_k.iter().any(|s| s.contains("mtp_full_mmvf")));
    assert!(!one_k.iter().any(|s| s.contains("mmvf_multi_kernel")));
}

/// The QSA layer's records come in the order of the kv chain between the projections.
fn assert_qsa_kv_chain_order(k: &[&str]) {
    let pos = |needle: &str| position_of(k, needle);
    let order = [
        "<quant Mixed",
        "<index_k",
        "<mmvq QsaK",
        "<mmvq QsaV",
        "<k_norm_rope",
        "tail q0",
        "<kv_append",
        "indexer_append q0",
        "<mmvq QsaQ",
        "<q_path",
        "<index_q_path",
        "<scores_topk",
        "<kv_resolve",
        "<attention",
        "<gate",
        "<quant Attention",
        "<mmvq QsaOut",
    ];
    let at: Vec<usize> = order.iter().map(|n| pos(n)).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{order:?} -> {at:?}");
}

#[test]
fn post_records_vram_then_pcie_experts_hit_add_and_combine() {
    let log = record(2, 1, false);
    let post = section(&log, "waitA 1", "stamp 0.24");
    let k = names(post);
    let order = ["waitA 1", "<experts Vram", "waitB 1", "<experts Pcie", "waitM 1", "cpu_rows", "<hit_add", "<combine"];
    let at: Vec<usize> =
        order.iter().map(|n| k.iter().position(|s| s == n).unwrap_or_else(|| panic!("{n} missing"))).collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
    // each tier is gate/up, swiglu, quantize, down
    let vram = names(section(&log, "<experts Vram", "experts Vram>"));
    assert_eq!(
        &vram[1..vram.len() - 1],
        ["window_moe_gu_16", "swiglu_entries_kernel", "quantize_q8_1_kernel", "window_moe_down_20"]
    );
    // the last layer writes the residual once per row
    let last = section(&log, "stamp 47.24", "stamp 48.0");
    assert_eq!(names(last).iter().filter(|s| **s == "mtp_full_native_write").count(), 2);
}

#[test]
fn split_windows_interleave_groups_but_keep_each_group_in_order() {
    let log = record(5, 2, false);
    // pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) ...: group B's first read follows A's FFN prep, then A's
    // experts
    let hcs: Vec<usize> =
        log.iter().enumerate().filter(|(_, s)| s.starts_with("<hc Attention")).map(|(i, _)| i).collect();
    let wa1 = log.iter().position(|s| s == "waitA 1").unwrap();
    let wa2 = log.iter().position(|s| s == "waitA 2").unwrap();
    assert!(hcs[0] < hcs[1] && hcs[1] < wa1 && wa1 < hcs[2] && hcs[2] < wa2);
    assert_eq!(log.iter().filter(|s| *s == "tail q0").count(), 1);
}

#[test]
fn the_attn_daily_switch_swaps_chunk_and_merge_and_keeps_everything_else() {
    let (m, fake) = geometry_and_fake(false);
    let mut policy = WindowPolicy::mode17();
    policy.qsa.attn_daily = true;
    let planner = Planner::new(&m, test_geometry(), policy, sm120(), &fake);
    let mut ops = PlanOps { planner, log: Vec::new(), t: 4 };
    record_window(&mut ops, &policy, 4, 1, false).unwrap();
    let on = ops.log;
    assert_eq!(on.iter().filter(|s| *s == "leleka_qsa_decode_chunk_daily").count(), 12);
    assert_eq!(on.iter().filter(|s| *s == "leleka_qsa_decode_merge_v2").count(), 12);
    assert!(!on.iter().any(|s| s == "leleka_qsa_decode_chunk" || s == "leleka_qsa_decode_merge"));
    // the same window without the switch: every other kernel name, in the same order
    let off = record(4, 1, false);
    let strip = |l: &[String]| l.iter().filter(|s| !s.contains("qsa_decode_")).cloned().collect::<Vec<_>>();
    assert_eq!(strip(&on), strip(&off));
    assert_eq!(off.iter().filter(|s| *s == "leleka_qsa_decode_chunk").count(), 12);
}

#[test]
fn chain_switches_swap_in_the_hoisted_kernels_and_the_default_keeps_the_originals() {
    use super::super::super::chain::{self, ChainFlags};
    let base = record(4, 1, false);
    assert!(base.iter().any(|s| s == "mtp_scalar_gr_split") && base.iter().any(|s| s == "mtp_scalar_gr_up"));
    assert!(!base.iter().any(|s| s.starts_with("chain_")));
    let on = chain::with_flags(
        ChainFlags { glue: true, ab: true, gr: true, qsa: true, tiny: true, head: true, mtp: true },
        || record(4, 1, false),
    );
    // every hc read: split norm -> (unchanged staged down) -> up; 96 reads per window
    assert_eq!(on.iter().filter(|s| *s == "chain_gr_split").count(), 96 + 0);
    assert_eq!(on.iter().filter(|s| *s == "chain_gr_up8").count(), 96);
    assert_eq!(
        on.iter().filter(|s| s.starts_with("chain_gr_down_t2w8_nb") || s.starts_with("chain_gr_down_w8_nb")).count(),
        96,
        "the down projection is the 8-warp register-row kernel"
    );
    assert!(!on.iter().any(|s| s == "mtp_scalar_gr_staged"));
    assert!(!on.iter().any(|s| s == "mtp_scalar_gr_split" || s == "mtp_scalar_gr_up"));
    assert_eq!(on.iter().filter(|s| *s == "chain_qsa_decode_chunk").count(), 12);
    assert!(!on.iter().any(|s| s == "leleka_qsa_decode_chunk"));
    assert!(on.iter().any(|s| s == "leleka_qsa_decode_merge"), "merge is unchanged");
    // the groups are independent
    let only_gr = chain::with_flags(ChainFlags { gr: true, ..ChainFlags::default() }, || record(4, 1, false));
    assert!(only_gr.iter().any(|s| s == "chain_gr_split") && only_gr.iter().any(|s| s == "leleka_qsa_decode_chunk"));
}

#[test]
fn the_head_mixes_every_row_then_the_head_owner_finishes() {
    let log = record(3, 1, false);
    let tail = section(&log, "stamp 48.0", "stamp 48.1");
    let k = names(tail);
    assert_eq!(k.iter().filter(|s| **s == "mtp_full_gr_norm").count(), 3);
    assert_eq!(k.iter().filter(|s| **s == "mtp_full_pre_final").count(), 3);
    assert_eq!(k[k.len() - 2], "head_tail");
}

#[test]
fn ple_runs_once_at_layer_one_row_by_row_with_each_rows_snapshot() {
    let log = record(2, 1, true);
    let l1 = section(&log, "stamp 1.0", "stamp 1.1");
    let k = names(l1);
    assert_eq!(k.iter().filter(|s| s.starts_with("<ple row")).count(), 2);
    let first = k.iter().position(|s| *s == "snapshot row0").unwrap();
    let second = k.iter().position(|s| *s == "<ple row1").unwrap();
    assert!(first < second, "row 0's snapshot precedes row 1's block");
    assert!(k.contains(&"<hc Attention apply=false"), "the PLE block replaced the pending write");
}
