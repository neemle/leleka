//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::super::kernels::{LayoutMap, test_geometry};
use super::*;

const BASE: u64 = 0x7000_0000_0000;
const KV: OriginalVerifyQsaKvBinding = OriginalVerifyQsaKvBinding {
    resident: [0x1_0000_0000, 0x1_1000_0000, 0x1_2000_0000, 0x1_2100_0000],
    table: 0x1_3000_0000,
    host: [0x2_0000_0000, 0x2_1000_0000, 0x2_2000_0000, 0x2_2100_0000],
    resolver: [0x1_3000_0000, 0x1_3100_0000, 0x1_3200_0000, 0x1_3300_0000, 0x1_3400_0000, 0x1_3500_0000, 0x1_3600_0000],
    slots: 8192,
    pooled: 0x1_4000_0000,
    pooled_bytes: 1026 * 512,
    dead: 0x1_4100_0000,
    dead_bytes: 512,
};
const W: QsaWeightAddrs = QsaWeightAddrs {
    q_norm: 0x3_0000_0000,
    k_norm: 0x3_0001_0000,
    index_q_norm: 0x3_0002_0000,
    index_k_proj: 0x3_1000_0000,
    index_q_proj: 0x3_2000_0000,
};
fn layer() -> QsaLayerAddrs {
    QsaLayerAddrs { weights: W, kv: KV }
}
fn identity() -> QsaRope {
    QsaRope::new(0.7498942, 1.0, 0.0, 0.0, 0.0, 1.0).unwrap()
}
fn rows(begin: usize, end: usize) -> Rows {
    Rows { begin, end, group: if begin == 0 { 0 } else { 1 } }
}
fn setup() -> (LayoutMap, OriginalVerifyGeometry) {
    let g = test_geometry();
    (LayoutMap::new(BASE, g), g)
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    BASE + m.layout.span(name).unwrap().offset as u64 + offset as u64
}
fn window(m: &LayoutMap, g: OriginalVerifyGeometry) -> QsaWindow<'_> {
    QsaWindow::new(m, g, OriginalVerifyQsaPolicy::mode17(), identity()).unwrap()
}

/// `.param` count the PTX declares for `entry`.
fn declared_params(ptx: &[u8], entry: &str) -> usize {
    let text = String::from_utf8_lossy(ptx);
    let head = format!(".entry {entry}(");
    let at = text.find(&head).unwrap_or_else(|| panic!("{entry} not declared"));
    let rest = &text[at..];
    let end = rest.find("\n)\n").expect("entry parameter list end");
    rest[..end].matches(".param").count()
}
fn assert_abi(l: &Launch) {
    assert_eq!(declared_params(l.asset.ptx, l.entry), l.args.len(), "{}", l.label());
}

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
    let source = include_str!("../original_verify_window_qsa_gate.cu");
    for e in GATE.entries {
        assert!(source.contains(&format!("extern \"C\" __global__ void {e}(")), "{e}");
    }
    // the body is the Original `gate`: second half of each [head][2][head_dim] row
    assert!(source.contains("q_full[head * 2 * head_dim + head_dim + channel]"));
    assert!(source.contains("1.0f / (1.0f + expf(-raw))"));
    assert!(include_str!("../../../../docs/cuda-seal-plan-additions-window.json").contains("--use_fast_math"));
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
    assert!(QsaRope::new(f32::NAN, 1.0, 0.0, 0.0, 0.0, 1.0).is_err());
    assert!(QsaRope::new(0.7, 0.0, 0.0, 0.0, 0.0, 1.0).is_err());
    assert!(QsaRope::new(0.7, 1.0, 0.0, 0.0, -1.0, 1.0).is_err());
    assert!(identity().is_identity());
    assert!(!QsaRope::new(0.7, 0.5, 0.0, 0.0, 1.0, 1.1).unwrap().is_identity());
}

#[test]
fn index_k_is_one_multi_gemv_when_batched_and_a_single_gemv_per_token_otherwise() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.index_k(2, &layer(), rows(0, n), true).unwrap();
        assert_eq!(l.len(), 1);
        let nt = if n <= 4 { "ELi4EE" } else { "ELi8EE" };
        assert!(l[0].entry.contains("ILi256") && l[0].entry.contains(nt), "{}", l[0].entry);
        assert_eq!((l[0].grid, l[0].block), ([128, 1, 1], [256, 1, 1]));
        // x = mixed, ldx = 2560, w, y = idx_raw layer 2 row 0, ldy = 128, n_in = 2560, n_tok
        assert_eq!(
            l[0].args,
            vec![
                A::P(at(&m, "mixed", 0)),
                A::I64(2560),
                A::P(W.index_k_proj),
                A::P(at(&m, "idx_raw_L", 2 * 8 * 128 * 4)),
                A::I64(128),
                A::I32(2560),
                A::I32(n as i32)
            ]
        );
        assert_abi(&l[0]);
    }
    // second group rows 3..5 of an 8 row bank: x at row 3, y at (layer 11 * 8 + 3) * 128 floats
    let l = w.index_k(11, &layer(), rows(3, 5), true).unwrap();
    assert_eq!(l[0].args[0], A::P(at(&m, "mixed", 3 * 2560 * 4)));
    assert_eq!(l[0].args[3], A::P(at(&m, "idx_raw_L", (11 * 8 + 3) * 128 * 4)));
    // per token
    let l = w.index_k(0, &layer(), rows(0, 3), false).unwrap();
    assert_eq!(l.len(), 3);
    for (t, launch) in l.iter().enumerate() {
        assert_eq!(launch.entry, "mtp_full_mmvf256");
        assert_eq!(
            launch.args,
            vec![A::P(at(&m, "mixed", t * 2560 * 4)), A::P(W.index_k_proj), A::P(at(&m, "idx_raw_L", t * 128 * 4)), A::I32(2560)]
        );
        assert_abi(launch);
    }
    // a lone row is never batched; layer and row bounds
    assert_eq!(w.index_k(0, &layer(), rows(0, 1), true).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(w.index_k(12, &layer(), rows(0, 2), true).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(w.index_k(0, &layer(), rows(0, 9), false).unwrap_err(), Error::InvalidQwenShape);
}

fn rope_param_count() -> usize {
    match rope_abi().unwrap() {
        RopeAbi::Frozen => 6,
        RopeAbi::Extended => 11,
    }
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
    let scaled = QsaRope::new(0.7498942, 0.5, 1.0, 20.0, 1.0, 1.1).unwrap();
    let w = QsaWindow::new(&m, g, OriginalVerifyQsaPolicy::mode17(), scaled).unwrap();
    let frozen = w.rope_with(RopeAbi::Frozen, 0x1000, 4, 256, 0x2000).unwrap_err();
    assert!(matches!(frozen, Error::InvalidDriverValue(msg) if msg.contains("ROPE-ARGS ABI 1")));
    let ext = w.rope_with(RopeAbi::Extended, 0x1000, 4, 256, 0x2000).unwrap();
    assert_eq!(ext.args.len(), 11);
    assert_eq!(ext.args[6..], [A::F32(0.5), A::F32(1.0), A::F32(20.0), A::F32(1.0), A::F32(1.1)]);
    let id = window(&m, g);
    let fro = id.rope_with(RopeAbi::Frozen, 0x1000, 128, 128, 0x2000).unwrap();
    assert_eq!(fro.args.len(), 6);
    assert_eq!(fro.grid, [1, 128, 1]);
    assert_eq!(id.rope_with(RopeAbi::Extended, 0x1000, 4, 256, 0x2000).unwrap().args.len(), 11);
    // positions are 4-byte aligned, widths 128/256 only
    assert!(id.rope_with(RopeAbi::Frozen, 0x1000, 4, 256, 0x2002).is_err());
    assert!(id.rope_with(RopeAbi::Frozen, 0x1000, 4, 64, 0x2000).is_err());
}

#[test]
fn kv_append_is_one_step_driven_launch_per_row_with_the_host_mirror() {
    let (m, g) = setup();
    let w = window(&m, g);
    let l = w.kv_append(4, &layer(), rows(1, 4)).unwrap();
    assert_eq!(l.len(), 3);
    for (i, launch) in l.iter().enumerate() {
        let t = 1 + i;
        assert_eq!((launch.entry, launch.grid, launch.block, launch.shared), ("mtp_original_append", [2, 4, 2], [64, 1, 1], 0));
        assert_eq!(
            launch.args,
            vec![
                A::P(KV.resident[0]),
                A::P(KV.resident[1]),
                A::P(KV.resident[2]),
                A::P(KV.resident[3]),
                A::P(KV.table),
                A::P(at(&m, "step", t * 16)),
                A::P(at(&m, "kcur", t * 512 * 4)),
                A::P(at(&m, "vcur", t * 512 * 4)),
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
    // the binding is validated at capture: aliased owners and short index keys refuse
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

#[test]
fn q_path_per_token_splits_and_rotates_each_token_in_order() {
    let (m, g) = setup();
    let w = window(&m, g);
    let l = w.q_path(7, &layer(), rows(0, 2), false).unwrap();
    assert_eq!(l.len(), 6);
    let names: Vec<&str> = l.iter().map(|x| x.entry).collect();
    assert_eq!(names, ["qsa_split_q", "qsa_decode_rms", "qsa_decode_rope", "qsa_split_q", "qsa_decode_rms", "qsa_decode_rope"]);
    assert_eq!(l[0].grid, [24, 1, 1]);
    assert_eq!(l[3].args, vec![A::P(at(&m, "qfull", 24 * 512 * 4)), A::P(at(&m, "qcur", 24 * 256 * 4)), A::I64(1)]);
    assert_eq!(l[5].args[5], A::P(at(&m, "pos", 24 * 4)));
    assert_eq!(l[4].grid, [24, 1, 1]);
}

#[test]
fn index_q_path_projects_512_outputs_then_norms_and_rotates_index_rows() {
    let (m, g) = setup();
    let w = window(&m, g);
    for n in 2..=8usize {
        let l = w.index_q_path(3, &layer(), rows(0, n), true).unwrap();
        assert_eq!(l.len(), 3);
        assert_eq!(
            l[0].args,
            vec![
                A::P(at(&m, "mixed", 0)),
                A::I64(2560),
                A::P(W.index_q_proj),
                A::P(at(&m, "qidx", 0)),
                A::I64(512),
                A::I32(2560),
                A::I32(n as i32)
            ]
        );
        assert_eq!(l[0].grid, [512, 1, 1]);
        assert_eq!((l[1].grid, l[1].args[1].clone(), l[1].args[3].clone()), ([4 * n as u32, 1, 1], A::P(W.index_q_norm), A::I32(128)));
        assert_eq!(l[2].grid, [1, 4 * n as u32, 1]);
        assert_eq!(l[2].args[3], A::I32(128));
        // pos_i = pos + MT * (NH + NKV)
        assert_eq!(l[2].args[5], A::P(at(&m, "pos", 8 * 26 * 4)));
        l.iter().for_each(assert_abi);
    }
    let l = w.index_q_path(0, &layer(), rows(6, 8), true).unwrap();
    assert_eq!(l[2].args[5], A::P(at(&m, "pos", (8 * 26 + 6 * 4) * 4)));
    // per token: single gemv (ldy == n_out), rows IQ, positions pos_ + t * NH
    let l = w.index_q_path(0, &layer(), rows(1, 3), false).unwrap();
    assert_eq!(l.len(), 6);
    assert_eq!(l[0].entry, "mtp_full_mmvf256");
    assert_eq!(l[0].args[2], A::P(at(&m, "qidx", 512 * 4)));
    assert_eq!(l[2].args[5], A::P(at(&m, "pos", 24 * 4)));
    assert_eq!(l[2].grid, [1, 4, 1]);
    assert_eq!(l[5].args[5], A::P(at(&m, "pos", 2 * 24 * 4)));
}

#[test]
fn scores_use_the_multi_query_kernel_then_the_radix_topk() {
    let (m, g) = setup();
    let w = window(&m, g);
    // max_blocks = 4096 / 4 + 2 = 1026, cap = 2051
    for n in 1..=8usize {
        let l = w.block_scores_topk(5, &layer(), rows(0, n)).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].entry, l[0].grid, l[0].block), ("qsa_decode_scores", [256, 1, 1], [256, 1, 1]));
        assert_eq!(
            l[0].args,
            vec![
                A::P(KV.pooled),
                A::P(KV.dead),
                A::P(at(&m, "qidx", 0)),
                A::P(at(&m, "step", 0)),
                A::I32(n as i32),
                A::I64(1026),
                A::P(at(&m, "scores", 0))
            ]
        );
        assert_eq!((l[1].entry, l[1].grid, l[1].block), ("qsa_topk_ref", [n as u32, 1, 1], [256, 1, 1]));
        assert_eq!(
            l[1].args,
            vec![A::P(at(&m, "scores", 0)), A::P(at(&m, "step", 0)), A::I64(1026), A::I64(2051), A::P(at(&m, "sel", 0))]
        );
        l.iter().for_each(assert_abi);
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

#[test]
fn attention_chunk_and_merge_grids_cover_33_chunks_per_query() {
    let (m, g) = setup();
    let w = window(&m, g);
    // ceil(2051 / 64) = 33 chunks; scratch floats = 33 * 24 * 258 + 64 = 204400
    let stride = 33 * 24 * 258 + 64;
    assert_eq!(stride, 204_400);
    for n in 1..=8usize {
        let l = w.decode_attention(2, &layer(), rows(0, n)).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!((l[0].entry, l[0].grid, l[0].block, l[0].shared), ("leleka_qsa_decode_chunk", [33, 2, n as u32], [256, 1, 1], 0));
        let acc = at(&m, "attn_scratch", 0);
        assert_eq!(
            l[0].args,
            vec![
                A::P(at(&m, "qcur", 0)),
                A::P(KV.resident[0]),
                A::P(KV.resident[1]),
                A::P(KV.resident[2]),
                A::P(KV.resident[3]),
                A::P(KV.table),
                A::P(at(&m, "sel", 0)),
                A::P(at(&m, "step", 0)),
                A::I32(2),
                A::I32(4),
                A::F32(0.0625),
                A::P(acc),
                // part_m after n_chunks * n_head * HD floats, part_l after n_chunks * n_head more
                A::P(acc + 33 * 24 * 256 * 4),
                A::P(acc + (33 * 24 * 256 + 33 * 24) * 4),
                A::I32(33),
                A::I32(2051),
                A::I64(stride as i64)
            ]
        );
        assert_eq!((l[1].entry, l[1].grid, l[1].block), ("leleka_qsa_decode_merge", [24, n as u32, 1], [256, 1, 1]));
        assert_eq!(
            l[1].args,
            vec![
                A::P(acc),
                A::P(acc + 33 * 24 * 256 * 4),
                A::P(acc + (33 * 24 * 256 + 33 * 24) * 4),
                A::I32(33),
                A::P(at(&m, "attn", 0)),
                A::I64(stride as i64)
            ]
        );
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
            vec![A::P(at(&m, "attn", 0)), A::P(at(&m, "qfull", 0)), A::P(at(&m, "attn32", 0)), A::I32(24 * n as i32), A::I32(256)]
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

#[test]
fn weight_sizes_are_the_original_tensor_shapes() {
    let g = test_geometry();
    assert_eq!(OriginalVerifyQsaBinding::sizes(&g), [1024, 1024, 512, 128 * 2560 * 2, 512 * 2560 * 2]);
    assert_eq!(max_blocks(&g), 1026);
    assert_eq!(scratch_floats(&g), 204_400);
    assert!(KV.validate(&g).is_ok());
}

#[test]
fn construction_refuses_unsupported_geometry_and_policy() {
    let (m, g) = setup();
    let mut bad = g;
    bad.selection = 2048;
    assert!(QsaWindow::new(&m, bad, OriginalVerifyQsaPolicy::mode17(), identity()).is_err());
    let mut p = OriginalVerifyQsaPolicy::mode17();
    p.kv_q4 = true;
    assert!(QsaWindow::new(&m, g, p, identity()).is_err());
}
