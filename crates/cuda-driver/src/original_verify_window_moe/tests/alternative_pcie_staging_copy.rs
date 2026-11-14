//! Tests of tests by topic (moved out of the test file by STRA-338):
//! the_alternative_pcie_staging_copy_kernels_are_sealed, sealed_assets_are_pinned_and_export_every_named_entry,
//! expert_asset_is_sealed_and_a_corrupted_copy_still_refuses_to_load,
//! expert_entries_match_the_cu_source_and_the_original_format_lists ....

use super::{
    A, BatchedRows, COMBINE, DOWN_ENTRIES, ELEMENT, EXPERTS, Error, GU_ENTRIES, HEAD_IQ_EXPERT, Launch, LayoutMap,
    MoeKnobs, PCIE_FAST, ROUTER, ROUTER_LEGACY, S2_HITS, SHARED, assert_abi, assets, at, d_qk, entries, entry_declared,
    gu_qk, map, plan_router, plan_shared_expert, proj, rows, shared_attributes, test_geometry, weights,
};

#[test]
fn the_alternative_pcie_staging_copy_kernels_are_sealed() {
    PCIE_FAST.assert_sealed_and_fail_closed();
    assert!(PCIE_FAST.sealed().is_ok());
}

#[test]
fn sealed_assets_are_pinned_and_export_every_named_entry() {
    for spec in [&ELEMENT, &ROUTER, &ROUTER_LEGACY, &SHARED, &HEAD_IQ_EXPERT, &S2_HITS, &COMBINE] {
        spec.sealed().unwrap_or_else(|e| panic!("{}: {e:?}", spec.name));
        let text = String::from_utf8_lossy(spec.ptx);
        for e in spec.entries {
            assert!(entry_declared(&text, e), "{} lacks {e}", spec.name);
        }
    }
    // the window's HEAD_IQ_EXPERT is the same file and pin as proj::HEAD_IQ
    assert_eq!(HEAD_IQ_EXPERT.sha, proj::HEAD_IQ.sha);
    assert!(HEAD_IQ_EXPERT.ptx == proj::HEAD_IQ.ptx);
}

#[test]
fn expert_asset_is_sealed_and_a_corrupted_copy_still_refuses_to_load() {
    // Sealed with nvcc 13.2.86 on 2026-10-15; structure and pin only (no numerical claim).
    EXPERTS.assert_sealed_and_fail_closed();
    assert_eq!(EXPERTS.entries.len(), 16);
    assert!(EXPERTS.unsealed.contains("original_verify_window_moe_experts.ptx"));
}

/// The format ids of a `#define <macro>(X) X(a) X(b) ...` line of the Original's head_iq source.
fn parse_format_macro(iq: &str, macro_name: &str) -> Vec<u32> {
    let line = iq.lines().find(|l| l.starts_with(&format!("#define {macro_name}(X)"))).expect(macro_name);
    line.split("X(").skip(1).map(|s| s.split(')').next().unwrap().parse().unwrap()).collect()
}

/// The entry tables list the formats of the Original, and every entry is exported and non-trivial.
fn assert_expert_entry_tables(iq: &str) {
    let gu: Vec<u32> = GU_ENTRIES.iter().map(|e| e.0).collect();
    let d: Vec<u32> = DOWN_ENTRIES.iter().map(|e| e.0).collect();
    assert_eq!(gu, parse_format_macro(iq, "STRATA_GU_FMTS"));
    assert_eq!(d, parse_format_macro(iq, "STRATA_D_FMTS"));
    for (t, name) in GU_ENTRIES {
        assert_eq!(*name, format!("window_moe_gu_{t}"));
        assert!(EXPERTS.has_entry(name) && gu_qk(*t) > 0);
    }
    for (t, name) in DOWN_ENTRIES {
        assert_eq!(*name, format!("window_moe_down_{t}"));
        assert!(EXPERTS.has_entry(name) && d_qk(*t) > 0);
    }
    assert_eq!(EXPERTS.entries.len(), GU_ENTRIES.len() + DOWN_ENTRIES.len());
}

/// The Original's per-type values-per-block (`Fmt<T>::qk`) used by `native_expert_supported`.
fn assert_expert_format_qk(iq: &str) {
    for (t, _) in GU_ENTRIES {
        let want = format!("template<> struct Fmt<{t}> {{ static constexpr int qk = {},", gu_qk(*t));
        assert!(iq.contains(&want), "{want}");
    }
    for (t, _) in DOWN_ENTRIES {
        let want = format!("template<> struct Fmt<{t}> {{ static constexpr int qk = {},", d_qk(*t));
        assert!(iq.contains(&want), "{want}");
    }
}

#[test]
fn expert_entries_match_the_cu_source_and_the_original_format_lists() {
    let cu = include_str!("../../original_verify_window_moe_experts.cu");
    assert!(cu.contains("window_moe_gu_##T") && cu.contains("window_moe_down_##T"));
    assert!(cu.contains("STRATA_GU_FMTS(STRATA_WINDOW_GU)") && cu.contains("STRATA_D_FMTS(STRATA_WINDOW_DOWN)"));
    let iq = include_str!("../../mtp_original_full_head_iq.cu");
    assert_expert_entry_tables(iq);
    // the Original's per-type values-per-block (Fmt<T>::qk) used by native_expert_supported
    assert_expert_format_qk(iq);
    assert_eq!((gu_qk(20), gu_qk(7), d_qk(16), d_qk(12), d_qk(0)), (0, 0, 0, 0, 0));
}

#[test]
fn asset_list_names_every_module_once() {
    let a = assets();
    let mut names: Vec<&str> = a.iter().map(|s| s.name).collect();
    names.sort_unstable();
    let len = names.len();
    names.dedup();
    assert_eq!(names.len(), len, "duplicate asset names");
    assert!(a.iter().any(|s| std::ptr::eq(*s, &EXPERTS)));
    assert!(shared_attributes(&MoeKnobs::mode17()).is_empty());
}

// ---- router ------------------------------------------------------------------------------

#[test]
fn batched_router_is_one_gemv_and_one_top10_over_the_groups_rows() {
    let m = map();
    let g = test_geometry();
    let l = plan_router(&m, &g, &MoeKnobs::mode17(), 0x9000_0000, BatchedRows::new(rows(3, 8, 1), true)).unwrap();
    assert_eq!(l.len(), 2);
    // bf16_gemv_fp32_mmvf_multi(mixed + 3*N, N, w, logits + 3*NE, NE, N, NE, 5): block 256, 5 rows -> 8-col kernel
    assert!(l[0].entry.contains("ILi256ELi8EE"));
    assert_eq!((l[0].grid, l[0].block), ([512, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(&m, "mixed", 3 * 2560 * 4)),
            A::I64(2560),
            A::P(0x9000_0000),
            A::P(at(&m, "logits", 3 * 512 * 4)),
            A::I64(512),
            A::I32(2560),
            A::I32(5)
        ]
    );
    // native_router_top10_multi: route<<<5, (32, 8)>>>(logits + 3*NE, ids + 3*K, w + 3*K)
    assert_eq!((l[1].entry, l[1].grid, l[1].block, l[1].shared), ("mtp_full_route", [5, 1, 1], [32, 8, 1], 0));
    assert_eq!(
        l[1].args,
        vec![A::P(at(&m, "logits", 3 * 512 * 4)), A::P(at(&m, "ids", 3 * 10 * 4)), A::P(at(&m, "w", 3 * 10 * 4))]
    );
    assert_abi(&l);
}

#[test]
fn batched_router_uses_the_four_column_kernel_up_to_four_rows() {
    let m = map();
    let g = test_geometry();
    for n in 2..=4usize {
        let l = plan_router(&m, &g, &MoeKnobs::mode17(), 0x9000_0000, BatchedRows::new(rows(0, n, 0), true)).unwrap();
        assert!(l[0].entry.contains("ILi256ELi4EE"), "{n}");
        assert_eq!(l[1].grid, [n as u32, 1, 1]);
    }
}

#[test]
fn per_row_router_follows_moe_route_for_every_row() {
    let m = map();
    let g = test_geometry();
    let l = plan_router(&m, &g, &MoeKnobs::mode17(), 0x9000_0000, BatchedRows::new(rows(1, 3, 0), false)).unwrap();
    // row 1: bf16_gemv_fp32_mmvf(mixed + N, w, logits + NE, N, NE) + native_router_top10; then row 2
    assert_eq!(entries(&l), ["mtp_full_mmvf256", "mtp_full_route", "mtp_full_mmvf256", "mtp_full_route"]);
    assert_eq!(l[0].grid, [512, 1, 1]);
    assert_eq!(
        l[0].args,
        vec![A::P(at(&m, "mixed", 2560 * 4)), A::P(0x9000_0000), A::P(at(&m, "logits", 512 * 4)), A::I32(2560)]
    );
    assert_eq!((l[1].grid, l[1].block), ([1, 1, 1], [32, 8, 1]));
    assert_eq!(
        l[3].args,
        vec![A::P(at(&m, "logits", 2 * 512 * 4)), A::P(at(&m, "ids", 2 * 10 * 4)), A::P(at(&m, "w", 2 * 10 * 4))]
    );
    assert_abi(&l);
}

#[test]
fn generic_router_is_the_original_router_top10_launch() {
    let m = map();
    let g = test_geometry();
    let mut knobs = MoeKnobs::mode17();
    knobs.native_router = false;
    let l = plan_router(&m, &g, &knobs, 0x9000_0000, BatchedRows::new(rows(0, 1, 0), false)).unwrap();
    assert_eq!(l.len(), 2);
    // threads = 512, smem = 512 (taken) + 512*8 (doubles) + 512*4 (floats) = 6656
    assert_eq!((l[1].grid, l[1].block, l[1].shared), ([1, 1, 1], [512, 1, 1], 6656));
    assert_eq!(
        l[1].args,
        vec![
            A::P(at(&m, "logits", 0)),
            A::I32(1),
            A::I32(512),
            A::I32(10),
            A::P(at(&m, "ids", 0)),
            A::P(at(&m, "w", 0))
        ]
    );
    assert_abi(&l);
    // the batched launch needs the native router
    assert_eq!(
        plan_router(&m, &g, &knobs, 0x9000_0000, BatchedRows::new(rows(0, 2, 0), true)).unwrap_err(),
        Error::InvalidQwenShape
    );
}

#[test]
fn router_fails_closed_precisely_without_native_bf16_and_on_bad_shapes() {
    let m = map();
    let g = test_geometry();
    let mut knobs = MoeKnobs::mode17();
    knobs.native_bf16 = false;
    let e = plan_router(&m, &g, &knobs, 1, BatchedRows::new(rows(0, 1, 0), false)).unwrap_err();
    match e {
        Error::InvalidDriverValue(s) => {
            assert!(s.starts_with("Original verifier producer unavailable: router: "), "{s}")
        }
        other => panic!("{other:?}"),
    }
    // the batched path never needs the bf16 conversion
    assert!(plan_router(&m, &g, &knobs, 0x9000_0000, BatchedRows::new(rows(0, 2, 0), true)).is_ok());
    // batched with one row, empty rows, rows past the window, group C
    let mode = MoeKnobs::mode17();
    assert!(plan_router(&m, &g, &mode, 1, BatchedRows::new(rows(0, 1, 0), true)).is_err());
    assert!(plan_router(&m, &g, &mode, 1, BatchedRows::new(rows(2, 2, 0), false)).is_err());
    assert!(plan_router(&m, &g, &mode, 1, BatchedRows::new(rows(0, 9, 0), false)).is_err());
    assert!(plan_router(&m, &g, &mode, 1, BatchedRows::new(rows(0, 1, 2), false)).is_err());
}

// ---- shared expert -----------------------------------------------------------------------

/// The shared expert's bf16 conversion, activation quantize, gate/up projections and swiglu (launches 0..=5).
fn assert_shared_expert_up_to_swiglu(m: &LayoutMap, l: &[Launch]) {
    assert!(l[0].entry.ends_with("to_bf16_kernelEPKfPtl"));
    assert_eq!((l[0].grid, l[0].block), ([40, 1, 1], [256, 1, 1])); // 4*2560 = 10240 elements
    assert_eq!(
        l[0].args,
        vec![A::P(at(m, "mixed", 2 * 2560 * 4)), A::P(at(m, "sh_bf16", 2 * 2560 * 2)), A::I64(10240)]
    );
    let xq = at(m, "xq", 0);
    let xm = at(m, "mixed", 2 * 2560 * 4);
    let gate = at(m, "sh_gate", 2 * 640 * 4);
    let up = at(m, "sh_up", 2 * 640 * 4);
    assert_eq!(l[1].entry, "head_quant");
    assert_eq!(l[1].args, vec![A::P(xm), A::P(xq), A::I32(4 * 2560)]);
    // gate/up: Q8_0, 4 columns: head_n8_t4_large, y rows n_ff floats apart
    assert_eq!(l[2].entry, "head_n8_t4_large");
    assert_eq!(l[2].args, vec![A::P(0x9200_0000), A::P(xq), A::P(gate), A::I32(2560), A::I32(640)]);
    assert_eq!(l[3].entry, "head_n8_t4_large");
    assert_eq!(l[3].args, vec![A::P(0x9300_0000), A::P(xq), A::P(up), A::I32(2560), A::I32(640)]);
    // native_swiglu_kernel<<<ceil(640*4/128) = 20, 128>>>(gate, up, gate, 2560)
    assert!(l[4].entry.ends_with("native_swiglu_kernelEPKfS3_Pfi"));
    assert_eq!((l[4].grid, l[4].block), ([20, 1, 1], [128, 1, 1]));
    assert_eq!(l[4].args, vec![A::P(gate), A::P(up), A::P(gate), A::I32(2560)]);
    // quantize the activated gate (640 elements per row) in place into xq, then the down projection
    assert_eq!(l[5].args, vec![A::P(gate), A::P(xq), A::I32(4 * 640)]);
}

/// The shared expert's down projection, scalar gate, sigmoid and row scale (launches 6..=9).
fn assert_shared_expert_down_and_gate(m: &LayoutMap, l: &[Launch]) {
    let xq = at(m, "xq", 0);
    let xm = at(m, "mixed", 2 * 2560 * 4);
    let shared = at(m, "shared", 2 * 2560 * 4);
    let gs = at(m, "sh_g", 2 * 4);
    // down: n_in = 640 values is "small" for Q8_0 (640/32 < 32 blocks per iteration)
    assert_eq!(l[6].entry, "head_n8_t4_small");
    assert_eq!(l[6].args, vec![A::P(0x9400_0000), A::P(xq), A::P(shared), A::I32(640), A::I32(2560)]);
    // the scalar gate: one GEMV (4 rows, ldy 1, n_out 1) and one sigmoid with thread t = token t
    assert!(l[7].entry.contains("ILi256ELi4EE"));
    assert_eq!(l[7].grid, [1, 1, 1]);
    assert_eq!(
        l[7].args,
        vec![A::P(xm), A::I64(2560), A::P(0x9100_0000), A::P(gs), A::I64(1), A::I32(2560), A::I32(4)]
    );
    assert!(l[8].entry.ends_with("native_scalar_sigmoid_multi_kernelEPf"));
    assert_eq!((l[8].grid, l[8].block, l[8].args.clone()), ([1, 1, 1], [4, 1, 1], vec![A::P(gs)]));
    // scale_rows_kernel<<<(20, 4), 128>>>(shared, g, 2560)
    assert!(l[9].entry.ends_with("scale_rows_kernelEPfPKfi"));
    assert_eq!((l[9].grid, l[9].block), ([20, 4, 1], [128, 1, 1]));
    assert_eq!(l[9].args, vec![A::P(shared), A::P(gs), A::I32(2560)]);
}

#[test]
fn batched_shared_expert_runs_the_shared_expert_multi_sequence_in_order() {
    let m = map();
    let g = test_geometry();
    let l = plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), BatchedRows::new(rows(2, 6, 1), true)).unwrap();
    // f32_to_bf16_bulk(4 rows), quantize x, MMVQ gate, MMVQ up, swiglu, quantize h, MMVQ down,
    // gate GEMV (multi), sigmoid (multi), scale rows
    assert_eq!(l.len(), 10);
    assert_shared_expert_up_to_swiglu(&m, &l);
    assert_shared_expert_down_and_gate(&m, &l);
    assert_abi(&l);
}

#[test]
fn single_row_shared_expert_uses_the_per_token_gate_and_single_row_projections() {
    let m = map();
    let g = test_geometry();
    let l = plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), BatchedRows::new(rows(0, 1, 0), true)).unwrap();
    // bulk, quantize, gate, up, swiglu, quantize, down, [mmvf + sigmoid], scale
    assert_eq!(l.len(), 10);
    assert_eq!((l[2].entry, l[6].entry), ("head_n8_s0", "head_n8_s1"));
    assert_eq!(l[7].entry, "mtp_full_mmvf256");
    assert_eq!(l[7].args, vec![A::P(at(&m, "mixed", 0)), A::P(0x9100_0000), A::P(at(&m, "sh_g", 0)), A::I32(2560)]);
    assert!(l[8].entry.ends_with("native_scalar_sigmoid_kernelEPf"));
    assert_eq!(l[8].block, [1, 1, 1]);
    assert_eq!(l[9].grid, [20, 1, 1]);
    assert_abi(&l);
}

#[test]
fn shared_expert_without_dec_batch_converts_and_gates_one_row_at_a_time() {
    let m = map();
    let g = test_geometry();
    let l =
        plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), BatchedRows::new(rows(1, 3, 0), false)).unwrap();
    // 2 conversions, the six projection / activation launches, 2 x (mmvf + sigmoid), scale
    assert_eq!(l.len(), 2 + 6 + 4 + 1);
    assert_eq!(
        (l[0].grid, l[0].args.clone()),
        ([10, 1, 1], vec![A::P(at(&m, "mixed", 2560 * 4)), A::P(at(&m, "sh_bf16", 2560 * 2)), A::I64(2560)])
    );
    assert_eq!(l[1].args[1], A::P(at(&m, "sh_bf16", 2 * 2560 * 2)));
    // the projections are still two-row launches, but the gate is per token
    assert_eq!(l[3].entry, "head_n8_t2_large");
    assert_eq!(
        l[8].args,
        vec![A::P(at(&m, "mixed", 2560 * 4)), A::P(0x9100_0000), A::P(at(&m, "sh_g", 4)), A::I32(2560)]
    );
    assert_eq!(l[10].args[2], A::P(at(&m, "sh_g", 2 * 4)));
    assert_eq!(l[12].grid, [20, 2, 1]);
    assert_abi(&l);
}
