//! Tests of tests by topic (moved out of the test file by STRA-338):
//! sealed_assets_are_pinned_and_export_every_named_entry, the_new_gate_asset_is_sealed_with_a_matching_source,
//! asset_set_has_distinct_names_and_the_bf16_projection_module,
//! the_cluster_policy_replaces_only_the_topk_launch_and_keeps_its_arguments ....

use super::{
    A, CLUSTER, Error, GATE, KV, Launch, LayoutMap, OriginalVerifyQsaPolicy, QsaRope, QsaWindow, RopeAbi,
    RopeCorrectionRange, RopeRows, W, assert_abi, assets, at, cluster_assets, identity, layer, max_blocks, proj,
    rope_param_count, rows, setup, shared_attributes, test_geometry, window,
};

#[test]
fn sealed_assets_are_pinned_and_export_every_named_entry() {
    for spec in assets() {
        spec.sealed().unwrap_or_else(|e| panic!("{}: {e:?}", spec.name));
        let text = String::from_utf8_lossy(spec.ptx);
        for e in spec.entries {
            assert!(text.contains(&format!(".entry {e}(")), "{} lacks {e}", spec.name);
        }
    }
}

#[test]
fn the_new_gate_asset_is_sealed_with_a_matching_source() {
    // Sealed with nvcc 13.2.86 on 2026-10-15; structure and pin only (no numerical claim).
    GATE.assert_sealed_and_fail_closed();
    assert_eq!(GATE.ptx.iter().filter(|&&b| b == 0).count(), 1);
    let source = include_str!("../../original_verify_window_qsa_gate.cu");
    for e in GATE.entries {
        assert!(source.contains(&format!("extern \"C\" __global__ void {e}(")), "{e}");
    }
    // the body is the Original `gate`: second half of each [head][2][head_dim] row
    assert!(source.contains("q_full[head * 2 * head_dim + head_dim + channel]"));
    assert!(source.contains("1.0f / (1.0f + expf(-raw))"));
    assert!(include_str!("../../../../../docs/cuda-seal-plan-additions-window.json").contains("--use_fast_math"));
}

#[test]
fn asset_set_has_distinct_names_and_the_bf16_projection_module() {
    let a = assets();
    let mut names: Vec<&str> = a.iter().map(|s| s.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), a.len());
    assert!(a.iter().any(|s| std::ptr::eq(*s, &proj::BF16)));
    let g = test_geometry();
    assert!(shared_attributes(&OriginalVerifyQsaPolicy::mode17(), &g).is_empty());
    assert!(cluster_assets(&OriginalVerifyQsaPolicy::mode17()).is_empty());
    // the cluster top-k: its module is loaded only on request and opts into the dynamic shared memory of its keys
    let p = OriginalVerifyQsaPolicy { cluster_topk: true, ..OriginalVerifyQsaPolicy::mode17() };
    assert!(cluster_assets(&p).iter().any(|s| std::ptr::eq(*s, &CLUSTER)));
    assert!(!a.iter().any(|s| std::ptr::eq(*s, &CLUSTER)), "the cluster module is not in the always-loaded list");
    let attributes = shared_attributes(&p, &g);
    assert_eq!(attributes.len(), 1);
    assert!(std::ptr::eq(attributes[0].0, &CLUSTER));
    assert_eq!((attributes[0].1, attributes[0].2), ("leleka_qsa_topk_cluster", max_blocks(&g).div_ceil(8) * 4));
    CLUSTER.assert_sealed_and_fail_closed();
}

#[test]
fn the_cluster_policy_replaces_only_the_topk_launch_and_keeps_its_arguments() {
    let (m, g) = setup();
    let reference = window(&m, g).block_scores_topk(0, &layer(), rows(0, 3)).unwrap();
    let p = OriginalVerifyQsaPolicy { cluster_topk: true, ..OriginalVerifyQsaPolicy::mode17() };
    let w = QsaWindow::new(&m, g, p, identity()).unwrap();
    let l = w.block_scores_topk(0, &layer(), rows(0, 3)).unwrap();
    assert_eq!(l.len(), 2);
    assert_eq!(l[0], reference[0], "the scores launch is untouched");
    assert_eq!(l[1].entry, "leleka_qsa_topk_cluster");
    assert_eq!((l[1].grid, l[1].block, l[1].cluster), ([8, 3, 1], [1024, 1, 1], 8));
    assert_eq!(l[1].shared as usize, max_blocks(&g).div_ceil(8) * 4);
    assert_eq!(l[1].args, reference[1].args, "scores, steps, max_blocks, cap, ids as qsa_topk_ref");
    assert_eq!(reference[1].cluster, 0);
    assert_abi(&l[1]);
}

#[test]
fn policy_refuses_every_variant_without_a_sealed_owner() {
    assert!(OriginalVerifyQsaPolicy::mode17().validate().is_ok());
    let base = OriginalVerifyQsaPolicy::mode17();
    let variants: [fn(&mut OriginalVerifyQsaPolicy); 8] = [
        |p| p.native_qsa = false,
        |p| p.native_rope = false,
        |p| p.kv_q4 = true,
        |p| p.kv_hybrid = true,
        |p| p.kv_rot = true,
        |p| p.without_key = true,
        |p| p.trace = true,
        |p| p.kv_streamed = false,
    ];
    let mut seen = std::collections::BTreeSet::new();
    for f in variants {
        let mut p = base;
        f(&mut p);
        match p.validate().unwrap_err() {
            Error::InvalidDriverValue(m) => {
                assert!(m.starts_with("Original verifier producer unavailable: qsa: "), "{m}");
                seen.insert(m);
            }
            e => panic!("{e:?}"),
        }
    }
    assert!(seen.len() >= 6, "reasons are specific: {seen:?}");
    let mut fp16 = base;
    fp16.kv_int8 = false;
    assert!(fp16.validate().is_err());
}

#[test]
fn rope_constants_refuse_tables_and_non_finite_values() {
    assert!(QsaRope::new(f32::NAN, 1.0, RopeCorrectionRange { low: 0.0, high: 0.0 }, 0.0, 1.0).is_err());
    assert!(QsaRope::new(0.7, 0.0, RopeCorrectionRange { low: 0.0, high: 0.0 }, 0.0, 1.0).is_err());
    assert!(QsaRope::new(0.7, 1.0, RopeCorrectionRange { low: 0.0, high: 0.0 }, -1.0, 1.0).is_err());
    assert!(identity().is_identity());
    assert!(!QsaRope::new(0.7, 0.5, RopeCorrectionRange { low: 0.0, high: 0.0 }, 1.0, 1.1).unwrap().is_identity());
}

/// One multi-token gemv of `n` rows: x = mixed, ldx = 2560, w, y = idx_raw layer 2 row 0, ldy = 128, n_in = 2560,
/// n_tok.
fn check_index_k_batched(m: &LayoutMap, l: &[Launch], n: usize) {
    assert_eq!(l.len(), 1);
    let nt = if n <= 4 { "ELi4EE" } else { "ELi8EE" };
    assert!(l[0].entry.contains("ILi256") && l[0].entry.contains(nt), "{}", l[0].entry);
    assert_eq!((l[0].grid, l[0].block), ([128, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(m, "mixed", 0)),
            A::I64(2560),
            A::P(W.index_k_proj),
            A::P(at(m, "idx_raw_L", 2 * 8 * 128 * 4)),
            A::I64(128),
            A::I32(2560),
            A::I32(n as i32)
        ]
    );
    assert_abi(&l[0]);
}

/// One single gemv per token, each reading its own `mixed` row and writing its own index row.
fn check_index_k_per_token(m: &LayoutMap, l: &[Launch]) {
    assert_eq!(l.len(), 3);
    for (t, launch) in l.iter().enumerate() {
        assert_eq!(launch.entry, "mtp_full_mmvf256");
        assert_eq!(
            launch.args,
            vec![
                A::P(at(m, "mixed", t * 2560 * 4)),
                A::P(W.index_k_proj),
                A::P(at(m, "idx_raw_L", t * 128 * 4)),
                A::I32(2560)
            ]
        );
        assert_abi(launch);
    }
}

#[test]
fn index_k_is_one_multi_gemv_when_batched_and_a_single_gemv_per_token_otherwise() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.index_k(2, &layer(), rows(0, n), true).unwrap();
        check_index_k_batched(&m, &l, n);
    }
    // second group rows 3..5 of an 8 row bank: x at row 3, y at (layer 11 * 8 + 3) * 128 floats
    let l = w.index_k(11, &layer(), rows(3, 5), true).unwrap();
    assert_eq!(l[0].args[0], A::P(at(&m, "mixed", 3 * 2560 * 4)));
    assert_eq!(l[0].args[3], A::P(at(&m, "idx_raw_L", (11 * 8 + 3) * 128 * 4)));
    // per token
    let l = w.index_k(0, &layer(), rows(0, 3), false).unwrap();
    check_index_k_per_token(&m, &l);
    // a lone row is never batched; layer and row bounds
    assert_eq!(w.index_k(0, &layer(), rows(0, 1), true).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(w.index_k(12, &layer(), rows(0, 2), true).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(w.index_k(0, &layer(), rows(0, 9), false).unwrap_err(), Error::InvalidQwenShape);
}

#[test]
fn k_norm_rope_batched_is_one_norm_and_one_rope_over_n_times_two_head_rows() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.k_norm_rope(1, &layer(), rows(0, n), true).unwrap();
        assert_eq!(l.len(), 2);
        let data = at(&m, "kcur", 0);
        assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_decode_rms", [2 * n as u32, 1, 1], [256, 1, 1]));
        assert_eq!(l[0].args, vec![A::P(data), A::P(W.k_norm), A::P(data), A::I32(256), A::F32(1e-6)]);
        assert_eq!((l[1].entry, l[1].grid, l[1].block), ("qsa_decode_rope", [1, 2 * n as u32, 1], [128, 1, 1]));
        // pos_k = pos + MT * NH = 8 * 24 ints
        assert_eq!(l[1].args[5], A::P(at(&m, "pos", 8 * 24 * 4)));
        assert_eq!(l[1].args[..5], [A::P(data), A::P(data), A::I32(2 * n as i32), A::I32(256), A::F32(0.7498942)]);
        assert_eq!(l[1].args.len(), rope_param_count());
        l.iter().for_each(assert_abi);
    }
    // second group: rows 5..8 start at token 5, 2 K rows per token
    let l = w.k_norm_rope(0, &layer(), rows(5, 8), true).unwrap();
    assert_eq!(l[0].args[0], A::P(at(&m, "kcur", 5 * 2 * 256 * 4)));
    assert_eq!(l[1].args[5], A::P(at(&m, "pos", (8 * 24 + 5 * 2) * 4)));
    assert_eq!(l[0].grid, [6, 1, 1]);
}

#[test]
fn k_norm_rope_per_token_uses_the_pos_rows_of_the_query_layout() {
    let (m, g) = setup();
    let w = window(&m, g);
    let l = w.k_norm_rope(0, &layer(), rows(2, 4), false).unwrap();
    assert_eq!(l.len(), 4);
    // token 2 then 3: NKV rows each, positions pos_ + t * NH
    assert_eq!(l[0].args[0], A::P(at(&m, "kcur", 2 * 512 * 4)));
    assert_eq!(l[0].grid, [2, 1, 1]);
    assert_eq!(l[1].args[5], A::P(at(&m, "pos", 2 * 24 * 4)));
    assert_eq!(l[3].args[5], A::P(at(&m, "pos", 3 * 24 * 4)));
    assert_eq!(l[3].grid, [1, 2, 1]);
}

#[test]
fn the_rope_entry_follows_the_declared_abi_and_refuses_scaling_on_frozen_ptx() {
    let (m, g) = setup();
    let scaled = QsaRope::new(0.7498942, 0.5, RopeCorrectionRange { low: 1.0, high: 20.0 }, 1.0, 1.1).unwrap();
    let w = QsaWindow::new(&m, g, OriginalVerifyQsaPolicy::mode17(), scaled).unwrap();
    let frozen = w.rope_with(RopeAbi::Frozen, RopeRows { data: 0x1000, rows: 4, width: 256 }, 0x2000).unwrap_err();
    assert!(matches!(frozen, Error::InvalidDriverValue(msg) if msg.contains("ROPE-ARGS ABI 1")));
    let ext = w.rope_with(RopeAbi::Extended, RopeRows { data: 0x1000, rows: 4, width: 256 }, 0x2000).unwrap();
    assert_eq!(ext.args.len(), 11);
    assert_eq!(ext.args[6..], [A::F32(0.5), A::F32(1.0), A::F32(20.0), A::F32(1.0), A::F32(1.1)]);
    let id = window(&m, g);
    let fro = id.rope_with(RopeAbi::Frozen, RopeRows { data: 0x1000, rows: 128, width: 128 }, 0x2000).unwrap();
    assert_eq!(fro.args.len(), 6);
    assert_eq!(fro.grid, [1, 128, 1]);
    assert_eq!(
        id.rope_with(RopeAbi::Extended, RopeRows { data: 0x1000, rows: 4, width: 256 }, 0x2000).unwrap().args.len(),
        11
    );
    // positions are 4-byte aligned, widths 128/256 only
    assert!(id.rope_with(RopeAbi::Frozen, RopeRows { data: 0x1000, rows: 4, width: 256 }, 0x2002).is_err());
    assert!(id.rope_with(RopeAbi::Frozen, RopeRows { data: 0x1000, rows: 4, width: 64 }, 0x2000).is_err());
}

/// Row `1 + i` of the window appends through one launch driven by its own step word, with the host mirror.
fn check_kv_append_launch(m: &LayoutMap, launch: &Launch, i: usize) {
    let t = 1 + i;
    assert_eq!(
        (launch.entry, launch.grid, launch.block, launch.shared),
        ("mtp_original_append", [2, 4, 2], [64, 1, 1], 0)
    );
    assert_eq!(
        launch.args,
        vec![
            A::P(KV.resident[0]),
            A::P(KV.resident[1]),
            A::P(KV.resident[2]),
            A::P(KV.resident[3]),
            A::P(KV.table),
            A::P(at(m, "step", t * 16)),
            A::P(at(m, "kcur", t * 512 * 4)),
            A::P(at(m, "vcur", t * 512 * 4)),
            A::I32(2),
            A::I32(256),
            A::I32(4),
            A::P(KV.host[0]),
            A::P(KV.host[1]),
            A::P(KV.host[2]),
            A::P(KV.host[3]),
        ]
    );
    assert_abi(launch);
}

/// The binding is validated at capture: aliased owners, short index keys and an unaligned table refuse.
fn check_kv_append_refusals(w: &QsaWindow<'_>) {
    let mut bad = layer();
    bad.kv.host[1] = bad.kv.resident[0];
    assert_eq!(w.kv_append(0, &bad, rows(0, 1)).unwrap_err(), Error::OutputAliasesInput);
    let mut short = layer();
    short.kv.pooled_bytes = 512;
    assert!(w.kv_append(0, &short, rows(0, 1)).is_err());
    // the serving image is exactly (max_cells / index_block + 1) rows: it must be admitted
    let mut serving = layer();
    serving.kv.pooled_bytes = (4096 / 4 + 1) * 512;
    assert!(w.kv_append(0, &serving, rows(0, 1)).is_ok());
    serving.kv.pooled_bytes -= 1;
    assert!(w.kv_append(0, &serving, rows(0, 1)).is_err());
    let mut unaligned = layer();
    unaligned.kv.table += 4;
    assert!(w.kv_append(0, &unaligned, rows(0, 1)).is_err());
}

#[test]
fn kv_append_is_one_step_driven_launch_per_row_with_the_host_mirror() {
    let (m, g) = setup();
    let w = window(&m, g);
    let l = w.kv_append(4, &layer(), rows(1, 4)).unwrap();
    assert_eq!(l.len(), 3);
    for (i, launch) in l.iter().enumerate() {
        check_kv_append_launch(&m, launch, i);
    }
    check_kv_append_refusals(&w);
}

#[test]
fn q_path_batched_is_split_norm_rope_over_n_times_24_head_rows() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.q_path(0, &layer(), rows(0, n), true).unwrap();
        assert_eq!(l.len(), 3);
        // cudaMemcpy2DAsync width HD*4 x n*NH rows, src pitch HD*2*4: T=n tokens of 24 heads
        assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_split_q", [24 * n as u32, 1, 1], [256, 1, 1]));
        assert_eq!(l[0].args, vec![A::P(at(&m, "qfull", 0)), A::P(at(&m, "qcur", 0)), A::I64(n as i64)]);
        assert_eq!(l[1].grid, [24 * n as u32, 1, 1]);
        assert_eq!(l[1].args[1], A::P(W.q_norm));
        assert_eq!(l[2].grid, [1, 24 * n as u32, 1]);
        // positions pos_ + tb * NH
        assert_eq!(l[2].args[5], A::P(at(&m, "pos", 0)));
        l.iter().for_each(assert_abi);
    }
    let l = w.q_path(0, &layer(), rows(4, 8), true).unwrap();
    assert_eq!(l[0].args[0], A::P(at(&m, "qfull", 4 * 24 * 512 * 4)));
    assert_eq!(l[0].args[1], A::P(at(&m, "qcur", 4 * 24 * 256 * 4)));
    assert_eq!(l[2].args[5], A::P(at(&m, "pos", 4 * 24 * 4)));
}
