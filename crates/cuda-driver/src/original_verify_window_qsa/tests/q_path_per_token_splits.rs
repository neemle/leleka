//! Tests of tests by topic (moved out of the test file by STRA-338):
//! q_path_per_token_splits_and_rotates_each_token_in_order,
//! index_q_path_projects_512_outputs_then_norms_and_rotates_index_rows,
//! scores_use_the_multi_query_kernel_then_the_radix_topk,
//! the_single_query_score_kernel_is_used_without_the_multi_policy ....

use super::{
    A, BASE, Error, GATE, KV, Launch, LayoutMap, OriginalVerifyQsaPolicy, QsaLayerAddrs, QsaWindow, SCORE_SINGLE, W,
    assert_abi, at, identity, layer, rows, setup, test_geometry, window,
};

#[test]
fn q_path_per_token_splits_and_rotates_each_token_in_order() {
    let (m, g) = setup();
    let w = window(&m, g);
    let l = w.q_path(7, &layer(), rows(0, 2), false).unwrap();
    assert_eq!(l.len(), 6);
    let names: Vec<&str> = l.iter().map(|x| x.entry).collect();
    assert_eq!(
        names,
        ["qsa_split_q", "qsa_decode_rms", "qsa_decode_rope", "qsa_split_q", "qsa_decode_rms", "qsa_decode_rope"]
    );
    assert_eq!(l[0].grid, [24, 1, 1]);
    assert_eq!(l[3].args, vec![A::P(at(&m, "qfull", 24 * 512 * 4)), A::P(at(&m, "qcur", 24 * 256 * 4)), A::I64(1)]);
    assert_eq!(l[5].args[5], A::P(at(&m, "pos", 24 * 4)));
    assert_eq!(l[4].grid, [24, 1, 1]);
}

/// The batched index-Q path of `n` rows: one 512-output projection, the norm and the rotation over `4 * n` index rows.
fn check_index_q_batched(m: &LayoutMap, l: &[Launch], n: usize) {
    assert_eq!(l.len(), 3);
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(m, "mixed", 0)),
            A::I64(2560),
            A::P(W.index_q_proj),
            A::P(at(m, "qidx", 0)),
            A::I64(512),
            A::I32(2560),
            A::I32(n as i32)
        ]
    );
    assert_eq!(l[0].grid, [512, 1, 1]);
    assert_eq!(
        (l[1].grid, l[1].args[1].clone(), l[1].args[3].clone()),
        ([4 * n as u32, 1, 1], A::P(W.index_q_norm), A::I32(128))
    );
    assert_eq!(l[2].grid, [1, 4 * n as u32, 1]);
    assert_eq!(l[2].args[3], A::I32(128));
    // pos_i = pos + MT * (NH + NKV)
    assert_eq!(l[2].args[5], A::P(at(m, "pos", 8 * 26 * 4)));
    l.iter().for_each(assert_abi);
}

/// The per-token index-Q path of rows 1..3: a single gemv per token, rows IQ, positions pos_ + t * NH.
fn check_index_q_per_token(m: &LayoutMap, l: &[Launch]) {
    assert_eq!(l.len(), 6);
    assert_eq!(l[0].entry, "mtp_full_mmvf256");
    assert_eq!(l[0].args[2], A::P(at(m, "qidx", 512 * 4)));
    assert_eq!(l[2].args[5], A::P(at(m, "pos", 24 * 4)));
    assert_eq!(l[2].grid, [1, 4, 1]);
    assert_eq!(l[5].args[5], A::P(at(m, "pos", 2 * 24 * 4)));
}

#[test]
fn index_q_path_projects_512_outputs_then_norms_and_rotates_index_rows() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.index_q_path(3, &layer(), rows(0, n), true).unwrap();
        check_index_q_batched(&m, &l, n);
    }
    let l = w.index_q_path(0, &layer(), rows(6, 8), true).unwrap();
    assert_eq!(l[2].args[5], A::P(at(&m, "pos", (8 * 26 + 6 * 4) * 4)));
    // per token: single gemv (ldy == n_out), rows IQ, positions pos_ + t * NH
    let l = w.index_q_path(0, &layer(), rows(1, 3), false).unwrap();
    check_index_q_per_token(&m, &l);
}

/// The multi-query score kernel and the radix top-k of `n` rows (max_blocks = 4096 / 4 + 2 = 1026, cap = 2051).
fn check_scores_topk_launches(m: &LayoutMap, l: &[Launch], n: usize) {
    assert_eq!(l.len(), 2);
    assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_decode_scores", [256, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[0].args,
        vec![
            A::P(KV.pooled),
            A::P(KV.dead),
            A::P(at(m, "qidx", 0)),
            A::P(at(m, "step", 0)),
            A::I32(n as i32),
            A::I64(1026),
            A::P(at(m, "scores", 0))
        ]
    );
    assert_eq!((l[1].entry, l[1].grid, l[1].block), ("qsa_topk_ref", [n as u32, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[1].args,
        vec![A::P(at(m, "scores", 0)), A::P(at(m, "step", 0)), A::I64(1026), A::I64(2051), A::P(at(m, "sel", 0))]
    );
    l.iter().for_each(assert_abi);
}

#[test]
fn scores_use_the_multi_query_kernel_then_the_radix_topk() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 1..=8usize {
        let l = w.block_scores_topk(5, &layer(), rows(0, n)).unwrap();
        check_scores_topk_launches(&m, &l, n);
    }
    // group B rows 4..7: q rows, steps (16 B), scores rows (1026 floats) and ids rows (2051 ints) offset by tb
    let l = w.block_scores_topk(5, &layer(), rows(4, 7)).unwrap();
    assert_eq!(l[0].args[2], A::P(at(&m, "qidx", 4 * 512 * 4)));
    assert_eq!(l[0].args[3], A::P(at(&m, "step", 4 * 16)));
    assert_eq!(l[0].args[6], A::P(at(&m, "scores", 4 * 1026 * 4)));
    assert_eq!(l[1].args[4], A::P(at(&m, "sel", 4 * 2051 * 4)));
    assert_eq!(l[1].grid, [3, 1, 1]);
}

#[test]
fn the_single_query_score_kernel_is_used_without_the_multi_policy() {
    let (m, g) = setup();
    let mut p = OriginalVerifyQsaPolicy::mode17();
    p.scores_multi = false;
    let w = QsaWindow::new(&m, g, p, identity()).unwrap();
    let l = w.block_scores_topk(0, &layer(), rows(0, 3)).unwrap();
    assert_eq!(l[0].entry, SCORE_SINGLE);
    // grid (ceil(1026 / 8), nq)
    assert_eq!((l[0].grid, l[0].block), ([129, 3, 1], [256, 1, 1]));
    assert_eq!(l[0].args.len(), 6);
    assert_eq!(l[0].args[4], A::I64(1026));
    assert_abi(&l[0]);
}

#[test]
fn production_context_geometry_scales_the_block_arrays() {
    let mut g = test_geometry();
    g.max_cells = 262144;
    let m = LayoutMap::new(BASE, g);
    let w = QsaWindow::new(&m, g, OriginalVerifyQsaPolicy::mode17(), identity()).unwrap();
    let mut kv = KV;
    kv.pooled_bytes = 65538 * 512;
    let l = QsaLayerAddrs { weights: W, kv };
    let launches = w.block_scores_topk(0, &l, rows(2, 4)).unwrap();
    assert_eq!(launches[0].args[5], A::I64(65538));
    assert_eq!(launches[0].args[6], A::P(at(&m, "scores", 2 * 65538 * 4)));
    assert_eq!(launches[1].args[2], A::I64(65538));
}

#[test]
fn resolve_is_the_clock_kernel_then_the_96_block_miss_copy() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 1..=8usize {
        let l = w.kv_resolve(9, &layer(), rows(0, n)).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].entry, l[0].grid, l[0].block), ("leleka_qsa_resolve", [1, 1, 1], [1024, 1, 1]));
        let mut want: Vec<A> = KV.resolver.iter().map(|&a| A::P(a)).collect();
        want.extend([A::P(at(&m, "sel", 0)), A::P(at(&m, "step", 0)), A::I32(n as i32), A::I64(8192)]);
        assert_eq!(l[0].args, want);
        assert_eq!((l[1].entry, l[1].grid, l[1].block), ("leleka_qsa_miss_copy", [96, 1, 1], [128, 1, 1]));
        let mut copy = vec![A::P(KV.resolver[4]), A::P(KV.resolver[5]), A::P(KV.resolver[6])];
        copy.extend(KV.host.iter().chain(&KV.resident).map(|&a| A::P(a)));
        assert_eq!(l[1].args, copy);
        l.iter().for_each(assert_abi);
    }
    let l = w.kv_resolve(0, &layer(), rows(3, 6)).unwrap();
    assert_eq!(l[0].args[7], A::P(at(&m, "sel", 3 * 2051 * 4)));
    assert_eq!(l[0].args[8], A::P(at(&m, "step", 3 * 16)));
    assert_eq!(l[0].args[9], A::I32(3));
    assert_eq!(l[0].args[10], A::I64(8192));
}

#[test]
fn resolve_launches_with_the_owners_resident_window_and_refuses_one_too_small() {
    let (m, g) = setup();
    let w = window(&m, g);
    // --kv-resident 20480: 5120 slots hold the selections of a whole 8-row window
    let mut l = layer();
    l.kv.slots = 5120;
    let launches = w.kv_resolve(0, &l, rows(0, 8)).unwrap();
    assert_eq!(launches[0].args[10], A::I64(5120));
    launches.iter().for_each(assert_abi);
    // fewer slots than the resolve block, or than one call can miss, is refused before any launch
    l.kv.slots = 1023;
    assert!(w.kv_resolve(0, &l, rows(0, 1)).is_err());
    l.kv.slots = 1024;
    assert!(w.kv_resolve(0, &l, rows(0, 1)).is_ok());
    assert!(w.kv_resolve(0, &l, rows(0, 2)).is_err());
}

/// Floats of one query's attention scratch: 33 chunks of 24 heads x (256 acc + m + l), plus 64.
const ATTN_STRIDE: usize = 33 * 24 * 258 + 64;

/// The chunk kernel over 33 chunks per query: `n` queries, the accumulators after `acc`, then `part_m` and `part_l`.
fn check_attention_chunk(m: &LayoutMap, l: &Launch, n: usize) {
    assert_eq!((l.entry, l.grid, l.block, l.shared), ("leleka_qsa_decode_chunk", [33, 2, n as u32], [256, 1, 1], 0));
    let acc = at(m, "attn_scratch", 0);
    assert_eq!(
        l.args,
        vec![
            A::P(at(m, "qcur", 0)),
            A::P(KV.resident[0]),
            A::P(KV.resident[1]),
            A::P(KV.resident[2]),
            A::P(KV.resident[3]),
            A::P(KV.table),
            A::P(at(m, "sel", 0)),
            A::P(at(m, "step", 0)),
            A::I32(2),
            A::I32(4),
            A::F32(0.0625),
            A::P(acc),
            // part_m after n_chunks * n_head * HD floats, part_l after n_chunks * n_head more
            A::P(acc + 33 * 24 * 256 * 4),
            A::P(acc + (33 * 24 * 256 + 33 * 24) * 4),
            A::I32(33),
            A::I32(2051),
            A::I64(ATTN_STRIDE as i64)
        ]
    );
}

/// The merge kernel over the same scratch: one block per head and query.
fn check_attention_merge(m: &LayoutMap, l: &Launch, n: usize) {
    let acc = at(m, "attn_scratch", 0);
    assert_eq!((l.entry, l.grid, l.block), ("leleka_qsa_decode_merge", [24, n as u32, 1], [256, 1, 1]));
    assert_eq!(
        l.args,
        vec![
            A::P(acc),
            A::P(acc + 33 * 24 * 256 * 4),
            A::P(acc + (33 * 24 * 256 + 33 * 24) * 4),
            A::I32(33),
            A::P(at(m, "attn", 0)),
            A::I64(ATTN_STRIDE as i64)
        ]
    );
}

#[test]
fn attention_chunk_and_merge_grids_cover_33_chunks_per_query() {
    let (m, g) = setup();
    let w = window(&m, g);
    // ceil(2051 / 64) = 33 chunks; scratch floats = 33 * 24 * 258 + 64 = 204400
    let stride = ATTN_STRIDE;
    assert_eq!(stride, 204_400);
    for n in 1..=8usize {
        let l = w.decode_attention(2, &layer(), rows(0, n)).unwrap();
        assert_eq!(l.len(), 2);
        check_attention_chunk(&m, &l[0], n);
        check_attention_merge(&m, &l[1], n);
        l.iter().for_each(assert_abi);
    }
    let l = w.decode_attention(2, &layer(), rows(5, 8)).unwrap();
    assert_eq!(l[0].args[0], A::P(at(&m, "qcur", 5 * 24 * 256 * 4)));
    assert_eq!(l[0].args[11], A::P(at(&m, "attn_scratch", 5 * stride * 4)));
    assert_eq!(l[0].args[6], A::P(at(&m, "sel", 5 * 2051 * 4)));
    assert_eq!(l[1].args[4], A::P(at(&m, "attn", 5 * 24 * 256 * 4)));
    // the per-query scratch region holds acc + m + l
    assert!(((33 * 24 * 258) as usize) < stride);
}

#[test]
fn gate_is_one_launch_over_n_times_24_heads_when_batched() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.gate(1, rows(0, n), true).unwrap();
        assert_eq!(l.len(), 1);
        // ceil(n * 24 * 256 / 256) blocks of 256 threads
        assert_eq!((l[0].entry, l[0].grid, l[0].block), ("verify_window_qsa_gate", [24 * n as u32, 1, 1], [256, 1, 1]));
        assert_eq!(
            l[0].args,
            vec![
                A::P(at(&m, "attn", 0)),
                A::P(at(&m, "qfull", 0)),
                A::P(at(&m, "attn32", 0)),
                A::I32(24 * n as i32),
                A::I32(256)
            ]
        );
    }
    let l = w.gate(1, rows(2, 5), false).unwrap();
    assert_eq!(l.len(), 3);
    assert_eq!(l[1].args[0], A::P(at(&m, "attn", 3 * 6144 * 4)));
    assert_eq!(l[1].args[1], A::P(at(&m, "qfull", 3 * 12288 * 4)));
    assert_eq!(l[1].args[2], A::P(at(&m, "attn32", 3 * 6144 * 4)));
    assert_eq!(l[1].args[3], A::I32(24));
    assert_eq!(l[1].grid, [24, 1, 1]);
}

#[test]
fn a_corrupted_gate_pin_fails_closed_by_name_but_other_plans_are_unaffected() {
    assert!(GATE.sealed().is_ok());
    // loading goes through `AssetSpec::sealed`, which names the refused asset; exercised on synthetic copies
    // (a one-byte-corrupted body and a wrong digest) of the real gate PTX
    let bytes = GATE.derived(crate::sealed_ptx::test_support::one_byte_corrupted(GATE.ptx), GATE.sha);
    let digest = GATE.derived(GATE.ptx, [3; 32]);
    for bad in [bytes, digest] {
        let err = bad.sealed().unwrap_err();
        assert!(matches!(err, Error::InvalidDriverValue(m) if m.contains("original_verify_window_qsa_gate.ptx")));
        assert!(!bad.entries.is_empty() && bad.has_entry("verify_window_qsa_gate"));
    }
    let (m, g) = setup();
    let w = window(&m, g);
    assert!(w.kv_resolve(0, &layer(), rows(0, 2)).is_ok());
    assert!(w.gate(0, rows(0, 2), true).is_ok());
}

#[test]
fn the_whole_layer_sequence_follows_verify_cpp_for_one_group() {
    // order of the producers' first launch across a batched QSA layer (projections excluded)
    let (m, g) = setup();
    let w = window(&m, g);
    let r = rows(0, 4);
    let a = layer();
    let mut seq: Vec<&str> = Vec::new();
    for l in [
        w.index_k(0, &a, r, true).unwrap(),
        w.k_norm_rope(0, &a, r, true).unwrap(),
        w.kv_append(0, &a, r).unwrap(),
        w.q_path(0, &a, r, true).unwrap(),
        w.index_q_path(0, &a, r, true).unwrap(),
        w.block_scores_topk(0, &a, r).unwrap(),
        w.kv_resolve(0, &a, r).unwrap(),
        w.decode_attention(0, &a, r).unwrap(),
        w.gate(0, r, true).unwrap(),
    ] {
        seq.extend(l.iter().map(|x| x.entry));
    }
    assert_eq!(seq.len(), 1 + 2 + 4 + 3 + 3 + 2 + 2 + 2 + 1);
    assert_eq!(seq[1], "qsa_decode_rms");
    assert_eq!(seq[seq.len() - 1], "verify_window_qsa_gate");
}
