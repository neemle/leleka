//! Tests of tests by topic (moved out of the test file by STRA-338):
//! head_mix_is_the_native_unfused_gr_read_per_token, ple_scratch_matches_ple_block_workspace_carving,
//! ple_row_with_a_bf16_key_follows_ple_block_native_order,
//! ple_row_with_a_native_key_quantizes_into_the_arena_and_runs_mmvq ....

use super::{
    A, Error, GrVariant, HC_DOWN_BYTES, HC_INJECT_BYTES, HC_NORM_BYTES, HC_UP_BYTES, HeadAddrs, Launch, LayoutMap,
    PLE_BATCH, PLE_CONV_BYTES, PLE_HISTORY_BYTES, PLE_KEY_BF16_BYTES, PLE_SCRATCH_BYTES, PLE_VALUE_BYTES, PleConfig,
    PleKey, SCRATCH_CONV, SCRATCH_GATE, SCRATCH_GATED, SCRATCH_NORM, SCRATCH_QUERY, SCRATCH_VALUE, arena, at,
    native_head_row_bytes, plan_head_mix, plan_ple_layer1, plan_ple_row, ple_addrs, rows, sm120, test_geometry, window,
};

// ------------------------------------------------------------------------------------ head
/// The five launches of head row `t`, against the native unfused gr read.
fn assert_head_mix_row(m: &LayoutMap, k: &[Launch], t: usize, mixed_base: u64) {
    let r = at(m, "R", t * 40_960);
    let xn = at(m, "xn", t * 40_960);
    let lo = at(m, "lo", t * 1280);
    let gated = at(m, "parts", t * 10 * 2560 * 4);
    let mixed = mixed_base + (t * 10_240) as u64;
    // 1. native_gr_rms_norm_weighted: hc blocks of 1024 threads
    assert_eq!((k[0].entry, k[0].grid, k[0].block), ("mtp_full_gr_norm", [4, 1, 1], [1024, 1, 1]));
    assert_eq!(k[0].args, vec![A::P(r), A::P(0xA000), A::P(xn), A::I32(2560), A::F32(1e-6)]);
    // 2. bf16_gemv_fp32_mmvf(xn, down -> lo, 10240 -> 320): mmvf block 256
    assert_eq!((k[1].entry, k[1].grid, k[1].block), ("mtp_full_mmvf256", [320, 1, 1], [256, 1, 1]));
    assert_eq!(k[1].args, vec![A::P(xn), A::P(0xB000), A::P(lo), A::I32(10_240)]);
    // 3. native_gr_down_silu(lo, 320, 1/4): ceil(320/256) = 2 blocks
    assert_eq!((k[2].entry, k[2].grid, k[2].block), ("mtp_full_down_silu", [2, 1, 1], [256, 1, 1]));
    assert_eq!(k[2].args, vec![A::P(lo), A::I32(320), A::F32(0.25)]);
    // 4. bf16_gemv_fp32_mmvf(lo, up -> gated, 320 -> 10240): mmvf block 160 (ceil(320/320) = 1 iteration)
    assert_eq!((k[3].entry, k[3].grid, k[3].block), ("mtp_full_mmvf160", [10_240, 1, 1], [160, 1, 1]));
    assert_eq!(k[3].args, vec![A::P(lo), A::P(0xC000), A::P(gated), A::I32(320)]);
    // 5. native_gr_pre_gated<false>(xn, gated, mixed, n, hc, 1/4): 10 blocks
    assert_eq!((k[4].entry, k[4].grid, k[4].block), ("mtp_full_pre_final", [10, 1, 1], [256, 1, 1]));
    assert_eq!(k[4].args, vec![A::P(xn), A::P(gated), A::P(mixed), A::I32(2560), A::I32(4), A::F32(0.25)]);
}

/// The whole window: 1..=8 rows; none beyond max_t; the non-native mmvf refuses.
fn assert_head_mix_row_bounds(m: &LayoutMap, w: &HeadAddrs, mixed_base: u64) {
    let g = test_geometry();
    assert!(plan_head_mix(window(m, &g, &sm120(GrVariant::Staged)), w, mixed_base, 8).is_ok());
    assert!(plan_head_mix(window(m, &g, &sm120(GrVariant::Staged)), w, mixed_base, 9).is_err());
    assert!(plan_head_mix(window(m, &g, &sm120(GrVariant::Staged)), w, mixed_base, 0).is_err());
    let mut non_native = sm120(GrVariant::Staged);
    non_native.native_mmvf = false;
    assert!(matches!(
        plan_head_mix(window(m, &g, &non_native), w, mixed_base, 1),
        Err(Error::InvalidDriverValue(s)) if s.contains("head")
    ));
}

#[test]
fn head_mix_is_the_native_unfused_gr_read_per_token() {
    let m = arena();
    let g = test_geometry();
    let w = HeadAddrs { norm: 0xA000, down: 0xB000, up: 0xC000 };
    let mixed_base = 0x9999_0000u64;
    let l = plan_head_mix(window(&m, &g, &sm120(GrVariant::Staged)), &w, mixed_base, 3).unwrap();
    assert_eq!(l.len(), 15);
    for t in 0..3usize {
        assert_head_mix_row(&m, &l[t * 5..t * 5 + 5], t, mixed_base);
    }
    assert_head_mix_row_bounds(&m, &w, mixed_base);
}

#[test]
fn ple_scratch_matches_ple_block_workspace_carving() {
    // 5 * hc_dim + n_embd + hc floats: key, query, norm, gated, conv, value, gate
    assert_eq!(PLE_SCRATCH_BYTES, 215_056);
    assert_eq!(SCRATCH_QUERY, 40_960);
    assert_eq!(SCRATCH_NORM, 81_920);
    assert_eq!(SCRATCH_GATED, 122_880);
    assert_eq!(SCRATCH_CONV, 163_840);
    assert_eq!(SCRATCH_VALUE, 204_800);
    assert_eq!(SCRATCH_GATE, 215_040);
    assert_eq!(SCRATCH_GATE + 16, PLE_SCRATCH_BYTES as u64);
}

/// The ten launches of a bf16-key PLE row, by entry name.
fn assert_ple_bf16_row_names(l: &[Launch]) {
    let names: Vec<&str> = l.iter().map(|x| x.entry).collect();
    assert_eq!(
        names,
        [
            "mtp_full_native_write", // the pending layer-0 gr_write
            "mtp_full_mmvf256",      // key = ple_key @ emb (10240 x 2560)
            "mtp_full_mmvf256",      // value = ple_value @ emb (2560 x 2560)
            "ple_rms",               // key norm -> d_query
            "ple_rms",               // hidden norm -> d_norm
            "ple_gate",
            "ple_broadcast",
            "ple_rms", // gated norm -> d_norm
            "ple_conv",
            "ple_history",
        ]
    );
}

/// The write, the two projections and the two norms of the row (`r` = the residual row, `s` = the scratch).
fn assert_ple_bf16_row_projections(l: &[Launch], r: u64, emb: u64) {
    let s = 0x6000_0000u64;
    assert_eq!(l[0].args[0], A::P(r));
    assert_eq!(l[0].args[3], A::P(r));
    // key: x = emb, y = scratch key (ldy = 10240), 2560 -> 10240
    assert_eq!(l[1].grid, [10_240, 1, 1]);
    assert_eq!(l[1].args, vec![A::P(emb), A::P(0x7000_0000), A::P(s), A::I32(2560)]);
    // value: y = scratch value, 2560 -> 2560
    assert_eq!(l[2].grid, [2560, 1, 1]);
    assert_eq!(l[2].args, vec![A::P(emb), A::P(0x5000_0000), A::P(s + 204_800), A::I32(2560)]);
    // postops: rms(key -> query), rms(hidden -> norm), gate(query, norm -> gate), ...
    assert_eq!(l[3].args, vec![A::P(s), A::P(0x5100_0000), A::P(s + 40_960)]);
    assert_eq!(l[4].args, vec![A::P(r), A::P(0x5200_0000), A::P(s + 81_920)]);
    assert_eq!((l[3].grid, l[3].block), ([4, 1, 1], [1024, 1, 1]));
}

/// The gate, broadcast, norm, conv and history launches of the row.
fn assert_ple_bf16_row_postops(l: &[Launch], r: u64) {
    let s = 0x6000_0000u64;
    assert_eq!((l[5].grid, l[5].block), ([4, 1, 1], [512, 1, 1]));
    assert_eq!(l[5].args, vec![A::P(s + 40_960), A::P(s + 81_920), A::P(s + 215_040), A::F32(1.0 / 2560f32.sqrt())]);
    assert_eq!((l[6].grid, l[6].block), ([40, 1, 1], [256, 1, 1]));
    assert_eq!(l[6].args, vec![A::P(s + 204_800), A::P(s + 215_040), A::P(s + 122_880), A::I32(1)]);
    assert_eq!(l[7].args, vec![A::P(s + 122_880), A::P(0x5300_0000), A::P(s + 81_920)]);
    // conv + residual: hidden = Rt in place
    assert_eq!(
        l[8].args,
        vec![
            A::P(0x6100_0000),
            A::P(s + 81_920),
            A::P(0x5400_0000),
            A::P(r),
            A::P(s + 122_880),
            A::P(s + 163_840),
            A::I32(1)
        ]
    );
    assert_eq!((l[8].grid, l[8].block), ([40, 1, 1], [256, 1, 1]));
    // history advance reads the normalized row from the workspace
    assert_eq!(l[9].args, vec![A::P(0x6100_0000), A::P(s + 81_920), A::I32(1)]);
    assert_eq!((l[9].grid, l[9].block), ([40, 1, 1], [256, 1, 1]));
}

#[test]
fn ple_row_with_a_bf16_key_follows_ple_block_native_order() {
    let m = arena();
    let g = test_geometry();
    let a = ple_addrs(PleKey::Bf16(0x7000_0000));
    let l = plan_ple_row(window(&m, &g, &sm120(GrVariant::Staged)), &PleConfig::mode17(), &a, 2).unwrap();
    assert_ple_bf16_row_names(&l);
    let r = at(&m, "R", 2 * 40_960);
    let emb = at(&m, "ple", 2 * 10_240);
    assert_ple_bf16_row_projections(&l, r, emb);
    assert_ple_bf16_row_postops(&l, r);
    for launch in &l[3..] {
        assert!(std::ptr::eq(launch.asset, &PLE_BATCH));
    }
}

#[test]
fn ple_row_with_a_native_key_quantizes_into_the_arena_and_runs_mmvq() {
    let m = arena();
    let g = test_geometry();
    let a = ple_addrs(PleKey::Native { ty: 42, data: 0x7100_0000 });
    let l = plan_ple_row(window(&m, &g, &sm120(GrVariant::Staged)), &PleConfig::mode17(), &a, 0).unwrap();
    let names: Vec<&str> = l.iter().map(|x| x.entry).collect();
    assert_eq!(&names[..4], &["mtp_full_native_write", "head_quant", "head_n42_s1", "mtp_full_mmvf256"]);
    assert_eq!(l.len(), 11);
    let q8 = at(&m, "xq", 0);
    let emb = at(&m, "ple", 0);
    assert_eq!(l[1].args, vec![A::P(emb), A::P(q8), A::I32(2560)]);
    // 2560 / 64 = 40 blocks < 64 per iteration: the "small" layout, 4 rows per block
    assert_eq!((l[2].grid, l[2].block), ([2560, 1, 1], [32, 4, 1]));
    assert_eq!(l[2].args, vec![A::P(0x7100_0000), A::P(q8), A::P(0x6000_0000), A::I32(2560), A::I32(10_240)]);
    // an unsupported native key type fails closed
    let bad = ple_addrs(PleKey::Native { ty: 14, data: 1 });
    assert_eq!(
        plan_ple_row(window(&m, &g, &sm120(GrVariant::Staged)), &PleConfig::mode17(), &bad, 0).unwrap_err(),
        Error::UnsupportedQwenOperation
    );
}

#[test]
fn ple_layer1_walks_the_group_rows_in_order_and_fails_closed_on_policy() {
    let m = arena();
    let g = test_geometry();
    let a = ple_addrs(PleKey::Bf16(0x7000_0000));
    let c = sm120(GrVariant::Staged);
    let out = plan_ple_layer1(window(&m, &g, &c), &PleConfig::mode17(), &a, rows(4, 7, 1)).unwrap();
    assert_eq!(out.iter().map(|(t, _)| *t).collect::<Vec<_>>(), [4, 5, 6]);
    assert!(out.iter().all(|(_, l)| l.len() == 10));
    let mut legacy = PleConfig::mode17();
    legacy.native_postops = false;
    assert!(matches!(
        plan_ple_layer1(window(&m, &g, &c), &legacy, &a, rows(0, 1, 0)),
        Err(Error::InvalidDriverValue(s)) if s.contains("ple_layer1")
    ));
    legacy = PleConfig::mode17();
    legacy.native_value_bf16 = false;
    assert!(plan_ple_row(window(&m, &g, &c), &legacy, &a, 0).is_err());
    assert!(plan_ple_row(window(&m, &g, &c), &PleConfig::mode17(), &a, 8).is_err());
}

// ---------------------------------------------------------------------------- byte sizes
#[test]
fn weight_byte_sizes_follow_the_hc_geometry() {
    // hc=4, N=2560, hc_lr=320
    assert_eq!(HC_NORM_BYTES, 4 * 2560 * 4);
    assert_eq!(HC_DOWN_BYTES, 320 * 4 * 2560 * 2);
    assert_eq!(HC_UP_BYTES, 4 * 2560 * 320 * 2);
    assert_eq!(HC_INJECT_BYTES, 4 * 4 * 2560 * 2);
    assert_eq!(PLE_HISTORY_BYTES, 9 * 4 * 2560 * 4);
    assert_eq!(PLE_VALUE_BYTES, 2560 * 2560 * 2);
    assert_eq!(PLE_KEY_BF16_BYTES, 10_240 * 2560 * 2);
    assert_eq!(PLE_CONV_BYTES, 4 * 10_240 * 2);
    // a Q2_0 key: 64-element blocks of 18 bytes -> 40 blocks per row
    assert_eq!(native_head_row_bytes(42, 2560).unwrap(), 40 * 18);
}
