//! Tests of tests by topic (moved out of the test file by STRA-338):
//! shared_gate_without_native_bf16_extra_reads_the_bf16_activation, shared_expert_covers_every_window_size,
//! expert_input_is_the_q8_1_row_quantizer_into_nat_xq, expert_blob_layout_matches_native_expert_layout ....

use super::{
    A, BatchedRows, EXPERTS, Error, ExpertGroupSite, ExpertTier, Launch, LaunchExtent, LayoutMap, MoeKnobs,
    OriginalVerifyExpertFormats, OriginalVerifyGeometry, Rows, WINDOW_LAYERS, assert_abi, at, entries, expert_blob,
    expert_scratch, formats, map, plan_expert_groups, plan_quantize_expert_input, plan_shared_expert, rows,
    test_geometry, weights,
};

/// The VRAM tier's group of `rows` in `layer`.
fn vram_site(layer: usize, rows: Rows) -> ExpertGroupSite {
    ExpertGroupSite { layer, rows, tier: ExpertTier::Vram, down_sub16: false }
}
/// The PCIe tier's group of `rows` in `layer`.
fn pcie_site(layer: usize, rows: Rows) -> ExpertGroupSite {
    ExpertGroupSite { layer, rows, tier: ExpertTier::Pcie, down_sub16: false }
}

#[test]
fn shared_gate_without_native_bf16_extra_reads_the_bf16_activation() {
    let m = map();
    let g = test_geometry();
    let mut knobs = MoeKnobs::mode17();
    knobs.native_bf16_extra = false;
    let l = plan_shared_expert(&m, &g, &knobs, &weights(), BatchedRows::new(rows(0, 2, 0), true)).unwrap();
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
        let l =
            plan_shared_expert(&m, &g, &MoeKnobs::mode17(), &weights(), BatchedRows::new(rows(0, n, 0), true)).unwrap();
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
    assert_eq!(b.words(), vec![16 | (20 << 32), 2560, 640, 660, 360, 422_400, 844_800, 1_766_400]);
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

/// PlanLayout(capx = 80): start 4, dst 85, tok 165, ptr 246, ptr2 406, start2 566; device stride 664 words.
fn plan_word_addr(m: &LayoutMap, word: usize) -> u64 {
    at(m, "plan", word * 4)
}

/// The gate/up launch of the Vram tier: grid ((2*640+7)/8 = 160, cap = 30), 256 threads.
fn assert_vram_gate_up_launch(m: &LayoutMap, l: &Launch) {
    let plan = |word: usize| plan_word_addr(m, word);
    let scratch = at(m, "hit_scratch", 0);
    let xq = at(m, "nat_xq", 0);
    let fa = 3 * 10 * 640 * 4;
    assert_eq!((l.entry, l.grid, l.block, l.shared), ("window_moe_gu_16", [160, 30, 1], [256, 1, 1], 0));
    assert_eq!(
        l.args,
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
}

/// The swiglu, quantize and down launches (1..=3) of the whole Vram-tier plan `l`.
fn assert_vram_swiglu_quantize_down(m: &LayoutMap, l: &[Launch]) {
    let plan = |word: usize| plan_word_addr(m, word);
    let scratch = at(m, "hit_scratch", 0);
    let fa = 3 * 10 * 640 * 4;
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
            A::P(at(m, "hit_out", 0))
        ]
    );
    assert_abi(&l[1..3]);
}

#[test]
fn vram_tier_reads_the_first_plan_arrays() {
    let m = map();
    let g = test_geometry();
    let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), vram_site(5, rows(0, 3, 0)));
    // the plan itself is pure data
    let l = l.unwrap();
    assert_eq!(entries(&l).len(), 4);
    // PlanLayout(capx = 80): start 4, dst 85, tok 165, ptr 246, ptr2 406, start2 566; device stride 664 words
    assert_vram_gate_up_launch(&m, &l[0]);
    assert_vram_swiglu_quantize_down(&m, &l);
}

#[test]
fn pcie_tier_uses_the_second_pointer_start_and_count_of_the_group() {
    let m = map();
    let g = test_geometry();
    // group B of a 5-row window: rows 3..5, plan block of group 1 (664 words further)
    let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), pcie_site(0, rows(3, 5, 1))).unwrap();
    let plan = |word: usize| at(&m, "plan", (664 + word) * 4);
    assert_eq!(
        l[0].args[..5],
        [A::P(plan(406)), A::P(plan(566)), A::P(plan(2)), A::P(plan(165)), A::P(at(&m, "nat_xq", 3 * 2880))]
    );
    assert_eq!(l[0].grid, [160, 20, 1]);
    assert_eq!(l[3].args[..4], [A::P(plan(406)), A::P(plan(566)), A::P(plan(2)), A::P(plan(85))]);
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
        let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &f, vram_site(layer, rows(0, 1, 0))).unwrap();
        (l[0].entry, l[3].entry)
    };
    assert_eq!(pick(0), ("window_moe_gu_16", "window_moe_down_20"));
    assert_eq!(pick(7), ("window_moe_gu_12", "window_moe_down_8"));
    assert_eq!(pick(8), ("window_moe_gu_42", "window_moe_down_42"));
    assert_eq!(pick(9), ("window_moe_gu_13", "window_moe_down_7"));
    // every launch names an entry of its asset
    for t in 0..8usize {
        let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &f, pcie_site(7, rows(0, t + 1, 0))).unwrap();
        assert_eq!(l[0].grid[1], ((t + 1) * 10) as u32);
        assert_eq!(l[3].grid[1], ((t + 1) * 10) as u32);
    }
}

/// The fused launch's arguments: the same group tables, activations and q8_1 output as the three kernels,
/// upstream's 88-byte layout; the down kernel untouched.
fn assert_gu_swiglu_arguments(fused: &[Launch], off: &[Launch]) {
    let gu = &off[0].args;
    let scratch_hq = match &off[2].args[1] {
        A::P(p) => *p,
        _ => unreachable!(),
    };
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
}

/// Layers whose gate/up format has no fused kernel keep the three-kernel plan; so does a knobs set without the
/// switch.
fn assert_gu_swiglu_layer_fallbacks(
    m: &LayoutMap,
    g: &OriginalVerifyGeometry,
    on: &MoeKnobs,
    f: &OriginalVerifyExpertFormats,
) {
    assert_eq!(entries(&plan_expert_groups(m, g, on, f, vram_site(7, rows(0, 3, 0))).unwrap())[0], "window_moe_gu_12");
    assert_eq!(
        entries(&plan_expert_groups(m, g, on, f, pcie_site(8, rows(0, 3, 0))).unwrap())[0],
        "sm120_moe_gu_swiglu_22"
    );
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
    let off = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &f, vram_site(0, rows(0, 3, 0))).unwrap();
    let fused = plan_expert_groups(&m, &g, &on, &f, vram_site(0, rows(0, 3, 0))).unwrap();
    assert_eq!(entries(&fused), ["sm120_moe_gu_swiglu_16", "window_moe_down_20"]);
    assert_eq!((fused[0].grid, fused[0].block, fused[0].shared), ([20, 30, 1], [512, 1, 1], 0));
    assert_gu_swiglu_arguments(&fused, &off);
    assert_gu_swiglu_layer_fallbacks(&m, &g, &on, &f);
    assert_eq!(entries(&off).len(), 4);
}

#[test]
fn expert_groups_refuse_s2_and_a_mismatched_geometry() {
    let m = map();
    let g = test_geometry();
    let mut s2 = MoeKnobs::mode17();
    s2.native_experts = false;
    assert!(matches!(
        plan_expert_groups(&m, &g, &s2, &formats(), vram_site(0, rows(0, 1, 0))),
        Err(Error::InvalidDriverValue(s)) if s.contains("expert_groups")
    ));
    let other = OriginalVerifyExpertFormats::new([(16, 20); WINDOW_LAYERS], 2560, 1280).unwrap();
    assert_eq!(
        plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &other, vram_site(0, rows(0, 1, 0))).unwrap_err(),
        Error::InvalidQwenShape
    );
    assert!(plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), vram_site(48, rows(0, 1, 0))).is_err());
}

#[test]
fn expert_launches_load_when_sealed_and_are_refused_on_a_corrupted_pin() {
    let m = map();
    let g = test_geometry();
    let l = plan_expert_groups(&m, &g, &MoeKnobs::mode17(), &formats(), vram_site(0, rows(0, 1, 0))).unwrap();
    assert!(std::ptr::eq(l[0].asset, &EXPERTS));
    assert!(l[0].asset.sealed().is_ok());
    assert!(l[1].asset.sealed().is_ok());
    // The same launch against a one-byte-corrupted copy of the asset (synthetic; the real PTX is untouched)
    // is refused with the asset's refusal text, exactly as the unsealed placeholder was.
    let bad = EXPERTS.derived(crate::sealed_ptx::test_support::one_byte_corrupted(EXPERTS.ptx), EXPERTS.sha);
    let launch =
        Launch::new(bad, l[0].entry, LaunchExtent::new(l[0].grid, l[0].block, l[0].shared), l[0].args.clone()).unwrap();
    assert_eq!(launch.asset.sealed().unwrap_err(), Error::InvalidDriverValue(EXPERTS.unsealed));
    assert!(launch.command().is_ok(), "the plan itself is pure data and unaffected");
}
