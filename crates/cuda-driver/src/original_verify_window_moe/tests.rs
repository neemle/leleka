//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::super::kernels::{LayoutMap, test_geometry};
use super::*;

const BASE: u64 = 0x2000_0000;

#[test]
fn the_alternative_pcie_staging_copy_kernels_are_sealed() {
    PCIE_FAST.assert_sealed_and_fail_closed();
    assert!(PCIE_FAST.sealed().is_ok());
}

fn map() -> LayoutMap {
    LayoutMap::new(BASE, test_geometry())
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    m.span(name, offset, 4).unwrap()
}
fn rows(begin: usize, end: usize, group: usize) -> Rows {
    Rows { begin, end, group }
}
fn weights() -> MoeLayerAddrs {
    MoeLayerAddrs {
        router: 0x9000_0000,
        gate_inp_shexp: 0x9100_0000,
        gate_shexp: NativeWeight { ty: 8, data: 0x9200_0000 },
        up_shexp: NativeWeight { ty: 8, data: 0x9300_0000 },
        down_shexp: NativeWeight { ty: 8, data: 0x9400_0000 },
    }
}
fn formats() -> OriginalVerifyExpertFormats {
    OriginalVerifyExpertFormats::new([(16, 20); WINDOW_LAYERS], 2560, 640).unwrap()
}
fn entries(l: &[Launch]) -> Vec<&'static str> {
    l.iter().map(|x| x.entry).collect()
}

// ---- assets ------------------------------------------------------------------------------

fn entry_declared(ptx: &str, e: &str) -> bool {
    ptx.contains(&format!(".entry {e}("))
}

/// `.param` type tokens of an entry's parameter list (the first token after `.param`).
fn param_types(ptx: &str, entry: &str) -> Vec<String> {
    let head = format!(".entry {entry}(");
    let start = ptx.find(&head).unwrap_or_else(|| panic!("{entry} missing")) + head.len();
    let rest = &ptx[start..];
    let end = rest.find("\n)").expect("parameter list end");
    rest[..end]
        .lines()
        .filter(|l| l.contains(".param"))
        .map(|l| l.split_whitespace().nth(1).unwrap().to_string())
        .collect()
}
fn expected_type(a: &A) -> &'static str {
    match a {
        A::P(_) | A::I64(_) | A::U64(_) => ".u64",
        A::I32(_) => ".u32",
        A::F32(_) => ".f32",
        A::Words(_) => ".align",
    }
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

#[test]
fn expert_entries_match_the_cu_source_and_the_original_format_lists() {
    let cu = include_str!("../original_verify_window_moe_experts.cu");
    assert!(cu.contains("window_moe_gu_##T") && cu.contains("window_moe_down_##T"));
    assert!(cu.contains("STRATA_GU_FMTS(STRATA_WINDOW_GU)") && cu.contains("STRATA_D_FMTS(STRATA_WINDOW_DOWN)"));
    let iq = include_str!("../mtp_original_full_head_iq.cu");
    let parse = |macro_name: &str| -> Vec<u32> {
        let line = iq.lines().find(|l| l.starts_with(&format!("#define {macro_name}(X)"))).expect(macro_name);
        line.split("X(").skip(1).map(|s| s.split(')').next().unwrap().parse().unwrap()).collect()
    };
    let gu: Vec<u32> = GU_ENTRIES.iter().map(|e| e.0).collect();
    let d: Vec<u32> = DOWN_ENTRIES.iter().map(|e| e.0).collect();
    assert_eq!(gu, parse("STRATA_GU_FMTS"));
    assert_eq!(d, parse("STRATA_D_FMTS"));
    for (t, name) in GU_ENTRIES {
        assert_eq!(*name, format!("window_moe_gu_{t}"));
        assert!(EXPERTS.has_entry(name) && gu_qk(*t) > 0);
    }
    for (t, name) in DOWN_ENTRIES {
        assert_eq!(*name, format!("window_moe_down_{t}"));
        assert!(EXPERTS.has_entry(name) && d_qk(*t) > 0);
    }
    assert_eq!(EXPERTS.entries.len(), GU_ENTRIES.len() + DOWN_ENTRIES.len());
    // the Original's per-type values-per-block (Fmt<T>::qk) used by native_expert_supported
    for (t, _) in GU_ENTRIES {
        let want = format!("template<> struct Fmt<{t}> {{ static constexpr int qk = {},", gu_qk(*t));
        assert!(iq.contains(&want), "{want}");
    }
    for (t, _) in DOWN_ENTRIES {
        let want = format!("template<> struct Fmt<{t}> {{ static constexpr int qk = {},", d_qk(*t));
        assert!(iq.contains(&want), "{want}");
    }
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

/// The ABI check: every launch of a SEALED asset names an entry whose `.param` list has exactly the
/// recorded argument count and widths.
fn assert_abi(launches: &[Launch]) {
    for l in launches {
        let text = String::from_utf8_lossy(l.asset.ptx);
        let types = param_types(&text, l.entry);
        let want: Vec<&str> = l.args.iter().map(expected_type).collect();
        assert_eq!(types, want, "{}", l.label());
    }
}

// ---- router ------------------------------------------------------------------------------

#[test]
fn batched_router_is_one_gemv_and_one_top10_over_the_groups_rows() {
    let m = map();
    let g = test_geometry();
    let l = plan_router(&m, &g, &MoeKnobs::mode17(), 0x9000_0000, rows(3, 8, 1), true).unwrap();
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
        let l = plan_router(&m, &g, &MoeKnobs::mode17(), 0x9000_0000, rows(0, n, 0), true).unwrap();
        assert!(l[0].entry.contains("ILi256ELi4EE"), "{n}");
        assert_eq!(l[1].grid, [n as u32, 1, 1]);
    }
}

#[test]
fn per_row_router_follows_moe_route_for_every_row() {
    let m = map();
    let g = test_geometry();
    let l = plan_router(&m, &g, &MoeKnobs::mode17(), 0x9000_0000, rows(1, 3, 0), false).unwrap();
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
    let l = plan_router(&m, &g, &knobs, 0x9000_0000, rows(0, 1, 0), false).unwrap();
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
        plan_router(&m, &g, &knobs, 0x9000_0000, rows(0, 2, 0), true).unwrap_err(),
        Error::InvalidQwenShape
    );
}

#[test]
fn router_fails_closed_precisely_without_native_bf16_and_on_bad_shapes() {
    let m = map();
    let g = test_geometry();
    let mut knobs = MoeKnobs::mode17();
    knobs.native_bf16 = false;
    let e = plan_router(&m, &g, &knobs, 1, rows(0, 1, 0), false).unwrap_err();
    match e {
        Error::InvalidDriverValue(s) => {
            assert!(s.starts_with("Original verifier producer unavailable: router: "), "{s}")
        }
        other => panic!("{other:?}"),
    }
    // the batched path never needs the bf16 conversion
    assert!(plan_router(&m, &g, &knobs, 0x9000_0000, rows(0, 2, 0), true).is_ok());
    // batched with one row, empty rows, rows past the window, group C
    let mode = MoeKnobs::mode17();
    assert!(plan_router(&m, &g, &mode, 1, rows(0, 1, 0), true).is_err());
    assert!(plan_router(&m, &g, &mode, 1, rows(2, 2, 0), false).is_err());
    assert!(plan_router(&m, &g, &mode, 1, rows(0, 9, 0), false).is_err());
    assert!(plan_router(&m, &g, &mode, 1, rows(0, 1, 2), false).is_err());
}

// ---- shared expert -----------------------------------------------------------------------

#[test]
fn batched_shared_expert_runs_the_shared_expert_multi_sequence_in_order() {
    let m = map();
    let g = test_geometry();
    let l = plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), rows(2, 6, 1), true).unwrap();
    // f32_to_bf16_bulk(4 rows), quantize x, MMVQ gate, MMVQ up, swiglu, quantize h, MMVQ down,
    // gate GEMV (multi), sigmoid (multi), scale rows
    assert_eq!(l.len(), 10);
    assert!(l[0].entry.ends_with("to_bf16_kernelEPKfPtl"));
    assert_eq!((l[0].grid, l[0].block), ([40, 1, 1], [256, 1, 1])); // 4*2560 = 10240 elements
    assert_eq!(
        l[0].args,
        vec![A::P(at(&m, "mixed", 2 * 2560 * 4)), A::P(at(&m, "sh_bf16", 2 * 2560 * 2)), A::I64(10240)]
    );
    let xq = at(&m, "xq", 0);
    let xm = at(&m, "mixed", 2 * 2560 * 4);
    let gate = at(&m, "sh_gate", 2 * 640 * 4);
    let up = at(&m, "sh_up", 2 * 640 * 4);
    let shared = at(&m, "shared", 2 * 2560 * 4);
    let gs = at(&m, "sh_g", 2 * 4);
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
    assert_abi(&l);
}

#[test]
fn single_row_shared_expert_uses_the_per_token_gate_and_single_row_projections() {
    let m = map();
    let g = test_geometry();
    let l = plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), rows(0, 1, 0), true).unwrap();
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
    let l = plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), rows(1, 3, 0), false).unwrap();
    // 2 conversions, the six projection / activation launches, 2 x (mmvf + sigmoid), scale
    assert_eq!(l.len(), 2 + 6 + 4 + 1);
    assert_eq!((l[0].grid, l[0].args.clone()), ([10, 1, 1], vec![A::P(at(&m, "mixed", 2560 * 4)), A::P(at(&m, "sh_bf16", 2560 * 2)), A::I64(2560)]));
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

#[test]
fn shared_gate_without_native_bf16_extra_reads_the_bf16_activation() {
    let m = map();
    let g = test_geometry();
    let mut knobs = MoeKnobs::mode17();
    knobs.native_bf16_extra = false;
    let l = plan_shared_expert(&m, &g, &knobs, &weights(), rows(0, 2, 0), true).unwrap();
    // one scalar_gate_kernel<<<1, 256>>>(x_bf16 + t*N, w, g + t, N) per token, no GEMV / sigmoid
    let gates: Vec<&Launch> = l.iter().filter(|x| x.entry.ends_with("scalar_gate_kernelEPKtS3_Pfi")).collect();
    assert_eq!(gates.len(), 2);
    assert_eq!((gates[0].grid, gates[0].block), ([1, 1, 1], [256, 1, 1]));
    assert_eq!(
        gates[1].args,
        vec![A::P(at(&m, "sh_bf16", 2560 * 2)), A::P(0x9100_0000), A::P(at(&m, "sh_g", 4)), A::I32(2560)]
    );
    assert!(!l.iter().any(|x| x.entry.contains("sigmoid")));
    assert_abi(&l);
}

#[test]
fn shared_expert_covers_every_window_size() {
    let m = map();
    let g = test_geometry();
    for n in 1..=8usize {
        let l = plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), rows(0, n, 0), true).unwrap();
        assert_eq!(l.last().unwrap().grid, [20, n as u32, 1]);
        assert_eq!(l[4].grid, [(640 * n).div_ceil(128) as u32, 1, 1]);
        assert_abi(&l);
    }
}

// ---- expert input, groups ----------------------------------------------------------------

#[test]
fn expert_input_is_the_q8_1_row_quantizer_into_nat_xq() {
    let m = map();
    let g = test_geometry();
    let l = plan_quantize_expert_input(&m, &g, &MoeKnobs::mode17(), rows(4, 8, 1)).unwrap();
    assert_eq!(l.len(), 1);
    assert!(l[0].entry.ends_with("quantize_q8_1_kernelEPKfP10block_q8_1x"));
    assert_eq!((l[0].grid, l[0].block), ([40, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[0].args,
        vec![A::P(at(&m, "mixed", 4 * 2560 * 4)), A::P(at(&m, "nat_xq", 4 * 2880)), A::I64(4 * 2560)]
    );
    assert_abi(&l);
    let mut s2 = MoeKnobs::mode17();
    s2.native_experts = false;
    assert!(matches!(
        plan_quantize_expert_input(&m, &g, &s2, rows(0, 1, 0)),
        Err(Error::InvalidDriverValue(s)) if s.contains("quantize_expert_input")
    ));
}

#[test]
fn expert_blob_layout_matches_native_expert_layout() {
    // IQ2_XXS gate/up (66 B per 256), IQ4_NL down (18 B per 32): n_embd 2560, n_ff 640
    let b = expert_blob(16, 20, 2560, 640).unwrap();
    assert_eq!((b.gu_row, b.d_row), (10 * 66, 20 * 18));
    assert_eq!((b.up_off, b.down_off), (640 * 660, 2 * 640 * 660));
    assert_eq!(b.bytes, 844_800 + 2560 * 360);
    assert_eq!(b.bytes % 16, 0);
    assert_eq!(
        b.words(),
        vec![16 | (20 << 32), 2560, 640, 660, 360, 422_400, 844_800, 1_766_400]
    );
    // Q4_K gate/up (144 B per 256) and Q8_0 down (34 B per 32)
    let q = expert_blob(12, 8, 2560, 640).unwrap();
    assert_eq!((q.gu_row, q.d_row, q.bytes), (1440, 680, 2 * 640 * 1440 + 2560 * 680));
    // Q2_0 (64 values, 18 B) on both sides
    let z = expert_blob(42, 42, 2560, 640).unwrap();
    assert_eq!((z.gu_row, z.d_row), (40 * 18, 10 * 18));
    // IQ4_XS down needs n_ff % 256 == 0: 640 is not; IQ4_NL gate/up and unknown types are refused
    assert_eq!(expert_blob(16, 23, 2560, 640).unwrap_err(), Error::UnsupportedQwenOperation);
    assert_eq!(expert_blob(20, 20, 2560, 640).unwrap_err(), Error::UnsupportedQwenOperation);
    assert_eq!(expert_blob(16, 99, 2560, 640).unwrap_err(), Error::UnsupportedQwenOperation);
    assert_eq!(expert_blob(16, 20, 2560, 650).unwrap_err(), Error::UnsupportedQwenOperation);
}

#[test]
fn expert_formats_validate_all_layers_and_report_blob_bytes() {
    let f = formats();
    assert_eq!(f.blob_bytes(0), Ok(1_766_400));
    assert_eq!(f.blob_bytes(47), Ok(1_766_400));
    assert!(f.blob_bytes(48).is_err());
    let mut mixed = [(16, 20); WINDOW_LAYERS];
    mixed[10] = (12, 8);
    let f = OriginalVerifyExpertFormats::new(mixed, 2560, 640).unwrap();
    assert_eq!(f.blob_bytes(10), Ok(2 * 640 * 1440 + 2560 * 680));
    assert_eq!(f.blob_bytes(11), Ok(1_766_400));
    mixed[30] = (20, 20);
    assert_eq!(OriginalVerifyExpertFormats::new(mixed, 2560, 640).unwrap_err(), Error::UnsupportedQwenOperation);
}

#[test]
fn expert_scratch_follows_native_expert_scratch_bytes() {
    // gate | up | h each cap*n_ff floats rounded to 256, then cap*(n_ff/32) q8_1 blocks rounded to 256
    assert_eq!(expert_scratch(10, 640), (25_600, 3 * 25_600 + 7_424)); // 10*20*36 = 7200 -> 7424
    assert_eq!(expert_scratch(80, 640), (204_800, 3 * 204_800 + 80 * 20 * 36));
    // rounding path (never reached by n_ff = 640 where cap * n_ff * 4 is a multiple of 256)
    assert_eq!(expert_scratch(1, 100), (512, 3 * 512 + 256));
}

#[test]
fn vram_tier_reads_the_first_plan_arrays() {
    let m = map();
    let g = test_geometry();
    let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), 5, rows(0, 3, 0), ExpertTier::Vram);
    // the plan itself is pure data
    let l = l.unwrap();
    assert_eq!(entries(&l).len(), 4);
    // PlanLayout(capx = 80): start 4, dst 85, tok 165, ptr 246, ptr2 406, start2 566; device stride 664 words
    let plan = |word: usize| at(&m, "plan", word * 4);
    let scratch = at(&m, "hit_scratch", 0);
    let xq = at(&m, "nat_xq", 0);
    let fa = 3 * 10 * 640 * 4;
    // gate/up: grid ((2*640+7)/8 = 160, cap = 30), 256 threads
    assert_eq!((l[0].entry, l[0].grid, l[0].block, l[0].shared), ("window_moe_gu_16", [160, 30, 1], [256, 1, 1], 0));
    assert_eq!(
        l[0].args,
        vec![
            A::P(plan(246)),
            A::P(plan(4)),
            A::P(plan(0)),
            A::P(plan(165)),
            A::P(xq),
            A::Words(vec![16 | (20 << 32), 2560, 640, 660, 360, 422_400, 844_800, 1_766_400]),
            A::P(scratch),
            A::P(scratch + fa as u64)
        ]
    );
    // swiglu_entries and quantize over cap * n_ff = 19200 values
    assert!(l[1].entry.ends_with("swiglu_entries_kernelEPKfS3_Pfx"));
    assert_eq!((l[1].grid, l[1].block), ([75, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[1].args,
        vec![A::P(scratch), A::P(scratch + fa as u64), A::P(scratch + 2 * fa as u64), A::I64(19_200)]
    );
    assert!(l[2].entry.ends_with("quantize_q8_1_kernelEPKfP10block_q8_1x"));
    assert_eq!(l[2].args, vec![A::P(scratch + 2 * fa as u64), A::P(scratch + 3 * fa as u64), A::I64(19_200)]);
    // down: grid ((2560+7)/8 = 320, 30)
    assert_eq!((l[3].entry, l[3].grid), ("window_moe_down_20", [320, 30, 1]));
    assert_eq!(
        l[3].args,
        vec![
            A::P(plan(246)),
            A::P(plan(4)),
            A::P(plan(0)),
            A::P(plan(85)),
            A::P(scratch + 3 * fa as u64),
            A::Words(vec![16 | (20 << 32), 2560, 640, 660, 360, 422_400, 844_800, 1_766_400]),
            A::P(at(&m, "hit_out", 0))
        ]
    );
    assert_abi(&l[1..3]);
}

#[test]
fn pcie_tier_uses_the_second_pointer_start_and_count_of_the_group() {
    let m = map();
    let g = test_geometry();
    // group B of a 5-row window: rows 3..5, plan block of group 1 (664 words further)
    let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), 0, rows(3, 5, 1), ExpertTier::Pcie).unwrap();
    let plan = |word: usize| at(&m, "plan", (664 + word) * 4);
    assert_eq!(
        l[0].args[..5],
        [A::P(plan(406)), A::P(plan(566)), A::P(plan(2)), A::P(plan(165)), A::P(at(&m, "nat_xq", 3 * 2880))]
    );
    assert_eq!(l[0].grid, [160, 20, 1]);
    assert_eq!(
        l[3].args[..4],
        [A::P(plan(406)), A::P(plan(566)), A::P(plan(2)), A::P(plan(85))]
    );
    // output rows of the group start at tb*K*N
    assert_eq!(l[3].args[6], A::P(at(&m, "hit_out", 3 * 10 * 2560 * 4)));
    assert_eq!(l[3].grid, [320, 20, 1]);
}

#[test]
fn expert_groups_pick_the_kernels_of_the_layers_formats() {
    let m = map();
    let g = test_geometry();
    let mut fmts = [(16, 20); WINDOW_LAYERS];
    fmts[7] = (12, 8);
    fmts[8] = (42, 42);
    fmts[9] = (13, 7);
    let f = OriginalVerifyExpertFormats::new(fmts, 2560, 640).unwrap();
    let pick = |layer: usize| {
        let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &f, layer, rows(0, 1, 0), ExpertTier::Vram).unwrap();
        (l[0].entry, l[3].entry)
    };
    assert_eq!(pick(0), ("window_moe_gu_16", "window_moe_down_20"));
    assert_eq!(pick(7), ("window_moe_gu_12", "window_moe_down_8"));
    assert_eq!(pick(8), ("window_moe_gu_42", "window_moe_down_42"));
    assert_eq!(pick(9), ("window_moe_gu_13", "window_moe_down_7"));
    // every launch names an entry of its asset
    for t in 0..8usize {
        let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &f, 7, rows(0, t + 1, 0), ExpertTier::Pcie).unwrap();
        assert_eq!(l[0].grid[1], ((t + 1) * 10) as u32);
        assert_eq!(l[3].grid[1], ((t + 1) * 10) as u32);
    }
}

#[test]
fn gu_swiglu_replaces_gate_up_swiglu_and_quantize_by_one_launch_and_keeps_the_down_kernel() {
    let m = map();
    let g = test_geometry();
    let mut fmts = [(16, 20); WINDOW_LAYERS];
    fmts[7] = (12, 8);
    fmts[8] = (22, 20);
    let f = OriginalVerifyExpertFormats::new(fmts, 2560, 640).unwrap();
    let mut on = MoeKnobs::mode17();
    on.gu_swiglu = true;
    let off = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &f, 0, rows(0, 3, 0), ExpertTier::Vram).unwrap();
    let fused = plan_expert_groups(&m, &g, &on, &f, 0, rows(0, 3, 0), ExpertTier::Vram).unwrap();
    assert_eq!(entries(&fused), ["sm120_moe_gu_swiglu_16", "window_moe_down_20"]);
    assert_eq!((fused[0].grid, fused[0].block, fused[0].shared), ([20, 30, 1], [512, 1, 1], 0));
    // the arguments: the same group tables, activations and q8_1 output as the three kernels, upstream's 88-byte layout
    let gu = &off[0].args;
    let scratch_hq = match &off[2].args[1] { A::P(p) => *p, _ => unreachable!() };
    assert_eq!(fused[0].args[..5], gu[..5]);
    assert_eq!(fused[0].args[6], A::P(scratch_hq));
    match (&fused[0].args[5], &gu[5]) {
        (A::Words(n), A::Words(o)) => {
            assert_eq!((n.len(), o.len()), (11, 8));
            assert_eq!(n[..8], o[..]);
            assert_eq!(n[8..], [0, 0, 0]);
        }
        _ => panic!("layout words"),
    }
    // the down kernel is untouched (same arguments, reading the same hq)
    assert_eq!(fused[1].args, off[3].args);
    assert_eq!(fused[1].entry, off[3].entry);
    // layers whose gate/up format has no fused kernel keep the three-kernel plan; so does a knobs set without the switch
    assert_eq!(entries(&plan_expert_groups(&m, &g, &on, &f, 7, rows(0, 3, 0), ExpertTier::Vram).unwrap())[0], "window_moe_gu_12");
    assert_eq!(entries(&plan_expert_groups(&m, &g, &on, &f, 8, rows(0, 3, 0), ExpertTier::Pcie).unwrap())[0], "sm120_moe_gu_swiglu_22");
    assert_eq!(entries(&off).len(), 4);
}

#[test]
fn expert_groups_refuse_s2_and_a_mismatched_geometry() {
    let m = map();
    let g = test_geometry();
    let mut s2 = MoeKnobs::mode17();
    s2.native_experts = false;
    assert!(matches!(
        plan_expert_groups(&m, &g, &s2, &formats(), 0, rows(0, 1, 0), ExpertTier::Vram),
        Err(Error::InvalidDriverValue(s)) if s.contains("expert_groups")
    ));
    let other = OriginalVerifyExpertFormats::new([(16, 20); WINDOW_LAYERS], 2560, 1280).unwrap();
    assert_eq!(
        plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &other, 0, rows(0, 1, 0), ExpertTier::Vram).unwrap_err(),
        Error::InvalidQwenShape
    );
    assert!(plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), 48, rows(0, 1, 0), ExpertTier::Vram).is_err());
}

#[test]
fn expert_launches_load_when_sealed_and_are_refused_on_a_corrupted_pin() {
    let m = map();
    let g = test_geometry();
    let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), 0, rows(0, 1, 0), ExpertTier::Vram).unwrap();
    assert!(std::ptr::eq(l[0].asset, &EXPERTS));
    assert!(l[0].asset.sealed().is_ok());
    assert!(l[1].asset.sealed().is_ok());
    // The same launch against a one-byte-corrupted copy of the asset (synthetic; the real PTX is untouched)
    // is refused with the asset's refusal text, exactly as the unsealed placeholder was.
    let bad = EXPERTS.derived(crate::sealed_ptx::test_support::one_byte_corrupted(EXPERTS.ptx), EXPERTS.sha);
    let launch = Launch::new(bad, l[0].entry, l[0].grid, l[0].block, l[0].shared, l[0].args.clone()).unwrap();
    assert_eq!(launch.asset.sealed().unwrap_err(), Error::InvalidDriverValue(EXPERTS.unsealed));
    assert!(launch.command().is_ok(), "the plan itself is pure data and unaffected");
}

// ---- hit add, combine ----------------------------------------------------------------------

#[test]
fn hit_add_scans_the_cpu_and_gpu_hits_of_the_group() {
    let m = map();
    let g = test_geometry();
    let l = plan_hit_add(&m, &g, rows(3, 5, 1)).unwrap();
    assert_eq!(l.len(), 1);
    assert!(l[0].entry.ends_with("add_hits_kernelEPfPKfPKiS6_i"));
    // grid (min(ceil(2560/256), 8) = 8, cap = 20), 256 threads
    assert_eq!((l[0].grid, l[0].block), ([8, 20, 1], [256, 1, 1]));
    let plan = |word: usize| at(&m, "plan", (664 + word) * 4);
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(&m, "parts", 3 * 10 * 2560 * 4)),
            A::P(at(&m, "hit_out", 3 * 10 * 2560 * 4)),
            A::P(plan(85)),
            A::P(plan(1)),
            A::I32(2560)
        ]
    );
    assert_abi(&l);
    assert_eq!(plan_hit_add(&m, &g, rows(0, 1, 0)).unwrap()[0].grid, [8, 10, 1]);
}

#[test]
fn batched_combine_is_one_launch_with_the_token_on_grid_y() {
    let m = map();
    let g = test_geometry();
    let l = plan_combine(&m, &g, &MoeKnobs::mode17(), rows(0, 8, 0), true).unwrap();
    assert_eq!(l.len(), 1);
    assert_eq!((l[0].entry, l[0].grid, l[0].block), ("mtp_full_combine", [10, 8, 1], [256, 1, 1]));
    assert_eq!(
        l[0].args,
        vec![
            A::P(at(&m, "parts", 0)),
            A::P(at(&m, "w", 0)),
            A::P(at(&m, "shared", 0)),
            A::P(at(&m, "bo", 0)),
            A::I64(2560),
            A::I32(10)
        ]
    );
    assert_abi(&l);
    let b = plan_combine(&m, &g, &MoeKnobs::mode17(), rows(4, 7, 1), true).unwrap();
    assert_eq!(b[0].grid, [10, 3, 1]);
    assert_eq!(b[0].args[0], A::P(at(&m, "parts", 4 * 10 * 2560 * 4)));
    assert_eq!(b[0].args[1], A::P(at(&m, "w", 4 * 10 * 4)));
    assert_eq!(b[0].args[2], A::P(at(&m, "shared", 4 * 2560 * 4)));
    assert_eq!(b[0].args[3], A::P(at(&m, "bo", 4 * 2560 * 4)));
}

#[test]
fn per_row_combine_is_native_combine_per_token_or_the_legacy_kernel() {
    let m = map();
    let g = test_geometry();
    let l = plan_combine(&m, &g, &MoeKnobs::mode17(), rows(1, 3, 0), false).unwrap();
    assert_eq!(l.len(), 2);
    assert_eq!((l[1].grid, l[1].block), ([10, 1, 1], [256, 1, 1]));
    assert_eq!(
        l[1].args,
        vec![
            A::P(at(&m, "parts", 2 * 10 * 2560 * 4)),
            A::P(at(&m, "w", 2 * 10 * 4)),
            A::P(at(&m, "shared", 2 * 2560 * 4)),
            A::P(at(&m, "bo", 2 * 2560 * 4)),
            A::I64(2560),
            A::I32(10)
        ]
    );
    assert_abi(&l);
    // a single-row window is never batched, even with native combine on
    let one = plan_combine(&m, &g, &MoeKnobs::mode17(), rows(0, 1, 0), false).unwrap();
    assert_eq!((one[0].entry, one[0].grid), ("mtp_full_combine", [10, 1, 1]));
    // moe_combine<<<ceil(N/128), 128>>>(parts, w, shared, y, N, K, has_shared = 1)
    let mut legacy = MoeKnobs::mode17();
    legacy.native_combine = false;
    let l = plan_combine(&m, &g, &legacy, rows(0, 2, 0), false).unwrap();
    assert_eq!(l.len(), 2);
    assert!(l[0].entry.ends_with("moe_combine_kernelEPKfS3_S3_Pfiii"));
    assert_eq!((l[0].grid, l[0].block), ([20, 1, 1], [128, 1, 1]));
    assert_eq!(l[1].args[4..], [A::I32(2560), A::I32(10), A::I32(1)]);
    assert_abi(&l);
    assert_eq!(plan_combine(&m, &g, &legacy, rows(0, 2, 0), true).unwrap_err(), Error::InvalidQwenShape);
    assert_eq!(plan_combine(&m, &g, &MoeKnobs::mode17(), rows(0, 1, 0), true).unwrap_err(), Error::InvalidQwenShape);
}

#[test]
fn plan_word_stays_inside_the_plan_span_and_the_two_groups() {
    let m = map();
    let g = test_geometry();
    assert_eq!(plan_word(&m, &g, 0, 0).unwrap(), at(&m, "plan", 0));
    assert_eq!(plan_word(&m, &g, 1, 647).unwrap(), at(&m, "plan", (664 + 647) * 4));
    assert!(plan_word(&m, &g, 0, 648).is_err());
    assert!(plan_word(&m, &g, 2, 0).is_err());
}
