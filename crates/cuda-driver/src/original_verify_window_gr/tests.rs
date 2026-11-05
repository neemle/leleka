//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

#[test]
fn the_tiled_down_projection_covers_every_row_and_token_with_four_two_token_tile_buffers() {
    use super::*;
    for tokens in 1..=8usize {
        let (grid, shared) = tiled_down_geometry(tokens);
        assert_eq!(grid[0], DOWN_BLOCKS, "41 blocks of 8 rows cover the 320 down rows and the 4 inject rows");
        assert_eq!(grid[0] as usize * 8, 328);
        assert_eq!(grid[1] as usize * 2 >= tokens && (grid[1] as usize - 1) * 2 < tokens, true, "{tokens} tokens in {} groups of two", grid[1]);
        assert_eq!(shared, 4 * tokens.min(2) as u32 * 5120);
        assert!(shared <= 40_960);
    }
}

use super::*;
use super::super::kernels::{LayoutMap, test_geometry};

const BASE: u64 = 0x7000_0000_0000;

fn arena() -> LayoutMap {
    LayoutMap::new(BASE, test_geometry())
}
fn at(m: &LayoutMap, name: &str, offset: usize) -> u64 {
    BASE + (m.layout.span(name).unwrap().offset + offset) as u64
}
fn weights() -> HcAddrs {
    HcAddrs { norm: 0x1000_0000, down: 0x2000_0000, up: 0x3000_0000, inject: 0x4000_0000 }
}
fn words(l: &Launch) -> &[u64] {
    match &l.args[..] {
        [A::Words(w)] => w,
        other => panic!("expected one by-value struct, got {other:?}"),
    }
}
fn rows(begin: usize, end: usize, group: usize) -> Rows {
    Rows { begin, end, group }
}
/// RTX-class sm_120: 99 KiB opt-in, 48 KiB default per block.
fn sm120(variant: GrVariant) -> GrConfig {
    GrConfig::from_device(variant, true, 12, 0, 101_376, 49_152)
}
fn entry_declared(ptx: &str, e: &str) -> bool {
    ptx.contains(&format!(".entry {e}(")) || ptx.contains(&format!(".visible .entry {e}("))
}

// ---------------------------------------------------------------------------------- assets
#[test]
fn assets_are_pinned_and_export_every_named_entry() {
    for spec in assets() {
        spec.sealed().unwrap_or_else(|e| panic!("{}: {e:?}", spec.name));
        let text = String::from_utf8_lossy(spec.ptx);
        for e in spec.entries {
            assert!(entry_declared(&text, e), "{} lacks {e}", spec.name);
        }
    }
    // the six fused-gr wrappers take ONE 912-byte by-value struct (the Original GrMulti)
    let text = String::from_utf8_lossy(GR_FUSED.ptx);
    for e in GR_FUSED.entries {
        assert!(text.contains(&format!("{e}_param_0[912]")), "{e} is not a GrMulti-by-value entry");
    }
}

#[test]
fn struct_layout_constants_match_fused_gr_args() {
    // FusedGrArgs: R,R_out,bool(+pad),bo,inj,wn,wd,wu,wi,float(+pad),lo,rs,inject,mixed = 112 bytes
    assert_eq!(ARGS_WORDS * 8, 112);
    // GrMulti: 8 * 112 + xn pointer + int T (+pad) = 912 bytes
    assert_eq!(MULTI_WORDS * 8, 912);
    assert_eq!((XN_WORD, T_WORD), (112, 113));
    assert_eq!(1e-6f32.to_bits(), 0x358637BD);
}

// ----------------------------------------------------------------- down_chunk replication
#[test]
fn down_chunk_on_big_cards_runs_the_2560_tile_with_all_eight_tokens() {
    let c = sm120(GrVariant::Staged);
    assert_eq!(c.tile, 2560);
    // 8 * 2560 * 4 = 81920 <= 101376 -> attribute is the full want
    assert_eq!(c.attr_down, Some(81_920));
    // staged: 2 * 8 * 1280 * 4 = 81920
    assert_eq!(c.attr_staged, Some(81_920));
    // capacity 101376 / 10240 = 9 -> clamped to 8, both kinds
    assert_eq!((c.chunk_plain, c.chunk_staged), (8, 8));
    assert_eq!(c.usable_shared, 101_376);
}

#[test]
fn down_chunk_on_turing_slices_staged_tokens_and_uses_the_1280_tile() {
    // sm_75: 64 KiB opt-in
    let c = GrConfig::from_device(GrVariant::Staged, true, 7, 5, 65_536, 49_152);
    assert_eq!(c.tile, 1280);
    assert_eq!(c.attr_down, Some(8 * 1280 * 4)); // 40960 fits
    assert_eq!(c.attr_staged, Some(65_536)); // 81920 > opt-in -> opt-in
    assert_eq!(c.chunk_plain, 8); // 65536 / 5120 = 12 -> 8
    assert_eq!(c.chunk_staged, 6); // 65536 / 10240 = 6 ("sm_75 carries 6 tokens")
}

#[test]
fn down_chunk_below_volta_uses_the_per_block_limit_and_never_less_than_one_token() {
    // sm_61 reports no usable opt-in: per-block limit 48 KiB
    let c = GrConfig::from_device(GrVariant::Plain, true, 6, 1, 0, 49_152);
    assert_eq!(c.tile, 2560);
    assert_eq!((c.chunk_plain, c.chunk_staged), (4, 4)); // 49152 / 10240
    assert_eq!((c.attr_down, c.attr_staged), (None, None));
    // sm_60 answers a 64 KiB opt-in it does not keep: the limit is still per block
    let c60 = GrConfig::from_device(GrVariant::Plain, true, 6, 0, 65_536, 49_152);
    assert_eq!(c60.usable_shared, 49_152);
    assert_eq!(c60.chunk_plain, 4);
    assert_eq!((c60.attr_down, c60.attr_staged), (None, None));
    // a card that cannot hold one token still reports a chunk of 1 (the launch is then refused)
    let tiny = GrConfig::from_device(GrVariant::Plain, true, 6, 1, 0, 4096);
    assert_eq!((tiny.chunk_plain, tiny.chunk_staged), (1, 1));
    let m = arena();
    assert_eq!(
        plan_hc_read(&m, &test_geometry(), &weights(), &tiny, HcHalf::Attention, false, rows(0, 2, 0)).unwrap_err(),
        Error::InvalidProjectionShape
    );
}

#[test]
fn shared_attributes_name_the_tile_kernel_of_the_card_and_the_staged_kernel() {
    let big = shared_attributes(&sm120(GrVariant::Staged));
    assert_eq!(big.len(), 2);
    assert_eq!((big[0].1, big[0].2), (E_DOWN2560, 81_920));
    assert_eq!((big[1].1, big[1].2), (E_STAGED, 81_920));
    assert!(big.iter().all(|a| std::ptr::eq(a.0, &GR_FUSED)));
    let turing = shared_attributes(&GrConfig::from_device(GrVariant::Staged, true, 7, 5, 65_536, 49_152));
    assert_eq!((turing[0].1, turing[0].2), (E_DOWN1280, 40_960));
    assert_eq!((turing[1].1, turing[1].2), (E_STAGED, 65_536));
}

#[test]
fn variant_follows_strata_hc_split() {
    assert_eq!(GrVariant::from_env_value(None), GrVariant::Staged);
    assert_eq!(GrVariant::from_env_value(Some("")), GrVariant::Staged);
    assert_eq!(GrVariant::from_env_value(Some("0")), GrVariant::Plain);
    assert_eq!(GrVariant::from_env_value(Some("1")), GrVariant::Split);
    assert_eq!(GrVariant::from_env_value(Some("2")), GrVariant::Staged);
}

// ------------------------------------------------------------------------------- hc_read
#[test]
fn staged_read_of_eight_rows_is_three_launch_kinds_with_the_multi_struct() {
    let m = arena();
    let g = test_geometry();
    let w = weights();
    let plan = plan_hc_read(&m, &g, &w, &sm120(GrVariant::Staged), HcHalf::Attention, true, rows(0, 8, 0)).unwrap();
    // norm: split, one block per token and stream
    assert_eq!((plan.norm.entry, plan.norm.grid, plan.norm.block, plan.norm.shared), (E_SPLIT, [8, 4, 1], [256, 1, 1], 0));
    // down: ONE launch, 41 blocks, dynamic shared = 8 tokens * 2 * 1280 * 4
    assert_eq!(plan.down.len(), 1);
    let d = &plan.down[0];
    assert_eq!((d.entry, d.grid, d.block, d.shared), (E_STAGED, [41, 1, 1], [256, 1, 1], 81_920));
    // up: 160 blocks of 16 columns
    assert_eq!((plan.up.entry, plan.up.grid, plan.up.block, plan.up.shared), (E_UP, [160, 1, 1], [256, 1, 1], 0));
    let full = words(&plan.norm).to_vec();
    assert_eq!(words(&plan.up), &full[..]);
    assert_eq!(words(d), &full[..]);
    assert_eq!(full.len(), 114);
    // trailer: xn = xn_ + tb*HC*N*4, T = 8
    assert_eq!(full[112], at(&m, "xn", 0));
    assert_eq!(full[113], 8);
    // token 3, attention half, apply
    let a = &full[3 * 14..4 * 14];
    assert_eq!(a[0], at(&m, "R", 3 * 40_960));
    assert_eq!(a[1], a[0]);
    assert_eq!(a[2], 1);
    assert_eq!(a[3], at(&m, "bo", 3 * 10_240));
    assert_eq!(a[4], at(&m, "inj2", 3 * 16));
    assert_eq!(&a[5..9], &[w.norm, w.down, w.up, w.inject]);
    assert_eq!(a[9], 0x358637BD);
    assert_eq!(a[10], at(&m, "lo", 3 * 1280));
    assert_eq!(a[11], at(&m, "rs", 3 * 16));
    assert_eq!(a[12], at(&m, "inj", 3 * 16));
    assert_eq!(a[13], at(&m, "mixed", 3 * 10_240));
    // every distinct row has its own addresses
    assert_ne!(full[0], full[14]);
}

#[test]
fn ffn_half_swaps_the_injection_buffers_and_apply_is_carried() {
    let m = arena();
    let g = test_geometry();
    let plan = plan_hc_read(&m, &g, &weights(), &sm120(GrVariant::Staged), HcHalf::Ffn, false, rows(0, 1, 0)).unwrap();
    let a = &words(&plan.norm)[..14];
    assert_eq!(a[2], 0);
    assert_eq!(a[4], at(&m, "inj", 0));
    assert_eq!(a[12], at(&m, "inj2", 0));
    // a single row: norm grid [1, 4]
    assert_eq!(plan.norm.grid, [1, 4, 1]);
    assert_eq!(words(&plan.norm)[113], 1);
    assert_eq!(plan.down[0].shared, 10_240);
}

#[test]
fn split_windows_read_their_own_rows_and_offset_the_scratch() {
    let m = arena();
    let g = test_geometry();
    // T = 7 -> groups [0,4) and [4,7): (T+1)/2 = 4
    let g1 = plan_hc_read(&m, &g, &weights(), &sm120(GrVariant::Staged), HcHalf::Ffn, true, rows(4, 7, 1)).unwrap();
    let w1 = words(&g1.norm);
    assert_eq!(w1[112], at(&m, "xn", 4 * 40_960));
    assert_eq!(w1[113], 3);
    assert_eq!(w1[0], at(&m, "R", 4 * 40_960));
    assert_eq!(w1[14 + 10], at(&m, "lo", 5 * 1280));
    assert_eq!(g1.norm.grid, [3, 4, 1]);
    assert_eq!(g1.down[0].shared, 3 * 10_240);
    // unused slots stay zero
    assert!(w1[3 * 14..112].iter().all(|&x| x == 0));
}

#[test]
fn plain_and_split_variants_pick_the_norm_and_the_tile_kernel() {
    let m = arena();
    let g = test_geometry();
    let plain = plan_hc_read(&m, &g, &weights(), &sm120(GrVariant::Plain), HcHalf::Attention, false, rows(0, 5, 0)).unwrap();
    assert_eq!((plain.norm.entry, plain.norm.grid), (E_NORM, [5, 1, 1]));
    assert_eq!((plain.down[0].entry, plain.down[0].shared), (E_DOWN2560, 5 * 2560 * 4));
    let split = plan_hc_read(&m, &g, &weights(), &sm120(GrVariant::Split), HcHalf::Attention, false, rows(0, 5, 0)).unwrap();
    assert_eq!((split.norm.entry, split.norm.grid), (E_SPLIT, [5, 4, 1]));
    assert_eq!(split.down[0].entry, E_DOWN2560);
    let turing = GrConfig::from_device(GrVariant::Plain, true, 7, 5, 65_536, 49_152);
    let t = plan_hc_read(&m, &g, &weights(), &turing, HcHalf::Attention, false, rows(0, 8, 0)).unwrap();
    assert_eq!((t.down[0].entry, t.down[0].shared), (E_DOWN1280, 8 * 1280 * 4));
}

#[test]
fn down_projection_is_chunked_by_the_card_capacity() {
    let m = arena();
    let g = test_geometry();
    let turing = GrConfig::from_device(GrVariant::Staged, true, 7, 5, 65_536, 49_152);
    let plan = plan_hc_read(&m, &g, &weights(), &turing, HcHalf::Attention, true, rows(0, 8, 0)).unwrap();
    // 8 tokens, 6 per launch -> 6 + 2
    assert_eq!(plan.down.len(), 2);
    assert_eq!((plan.down[0].shared, plan.down[1].shared), (61_440, 20_480));
    let full = words(&plan.norm).to_vec();
    let first = words(&plan.down[0]);
    let second = words(&plan.down[1]);
    // the first chunk is a FRESH struct: tokens 0..6, T = 6, same xn
    assert_eq!(first[113], 6);
    assert_eq!(first[112], full[112]);
    assert_eq!(&first[..6 * 14], &full[..6 * 14]);
    assert!(first[6 * 14..112].iter().all(|&x| x == 0));
    // the second: tokens 6..8 moved to slots 0..2, xn advanced by 6 * D floats, T = 2
    assert_eq!(second[113], 2);
    assert_eq!(second[112], full[112] + 6 * 40_960);
    assert_eq!(&second[..2 * 14], &full[6 * 14..8 * 14]);
    assert!(second[2 * 14..112].iter().all(|&x| x == 0));
    // norm and up still see all eight tokens
    assert_eq!(words(&plan.up), &full[..]);
    assert_eq!(plan.norm.grid, [8, 4, 1]);
    assert_eq!(plan.clone().launches().len(), 4);
    // launches() keeps the Original order: norm, down..., up
    let order: Vec<&str> = plan.launches().iter().map(|l| l.entry).collect();
    assert_eq!(order, [E_SPLIT, E_STAGED, E_STAGED, E_UP]);
}

#[test]
fn hc_read_validates_rows_and_geometry() {
    let m = arena();
    let g = test_geometry();
    let c = sm120(GrVariant::Staged);
    let w = weights();
    assert!(plan_hc_read(&m, &g, &w, &c, HcHalf::Attention, false, rows(3, 3, 0)).is_err());
    assert!(plan_hc_read(&m, &g, &w, &c, HcHalf::Attention, false, rows(0, 9, 0)).is_err());
    assert!(plan_hc_read(&m, &g, &w, &c, HcHalf::Attention, false, rows(7, 9, 1)).is_err());
    let mut odd = g;
    odd.hc = 8;
    assert_eq!(
        plan_hc_read(&m, &odd, &w, &c, HcHalf::Attention, false, rows(0, 1, 0)).unwrap_err(),
        Error::InvalidQwenShape
    );
    // every T = 1..=8 and both groups of the split window plan
    for t in 1..=8usize {
        let first = (t + 1) / 2;
        let groups = if t >= 2 { vec![(0, first), (first, t)] } else { vec![(0, t)] };
        for (gi, (b, e)) in groups.into_iter().enumerate() {
            let plan = plan_hc_read(&m, &g, &w, &c, HcHalf::Attention, true, rows(b, e, gi)).unwrap();
            assert_eq!(words(&plan.up)[113], (e - b) as u64);
            assert_eq!(plan.norm.grid[0], (e - b) as u32);
        }
    }
}

// ----------------------------------------------------------------------------- final write
#[test]
fn final_write_is_native_post_in_place_per_row() {
    let m = arena();
    let g = test_geometry();
    let l = plan_final_write(&m, &g, &sm120(GrVariant::Staged), rows(2, 5, 0)).unwrap();
    assert_eq!(l.len(), 3);
    for (i, launch) in l.iter().enumerate() {
        let t = 2 + i;
        assert!(std::ptr::eq(launch.asset, &GR_POST));
        assert_eq!((launch.entry, launch.grid, launch.block, launch.shared), ("mtp_full_native_write", [40, 1, 1], [256, 1, 1], 0));
        assert_eq!(
            launch.args,
            vec![
                A::P(at(&m, "R", t * 40_960)),
                A::P(at(&m, "bo", t * 10_240)),
                A::P(at(&m, "inj2", t * 16)),
                A::P(at(&m, "R", t * 40_960)),
                A::I32(2560),
                A::I32(4),
                A::F32(0.25),
            ]
        );
    }
    let mut non_native = sm120(GrVariant::Staged);
    non_native.native_mmvf = false;
    assert!(matches!(
        plan_final_write(&m, &g, &non_native, rows(0, 1, 0)),
        Err(Error::InvalidDriverValue(s)) if s.contains("final_write")
    ));
}

// ------------------------------------------------------------------------------------ head
#[test]
fn head_mix_is_the_native_unfused_gr_read_per_token() {
    let m = arena();
    let g = test_geometry();
    let w = HeadAddrs { norm: 0xA000, down: 0xB000, up: 0xC000 };
    let mixed_base = 0x9999_0000u64;
    let l = plan_head_mix(&m, &g, &w, &sm120(GrVariant::Staged), mixed_base, 3).unwrap();
    assert_eq!(l.len(), 15);
    for t in 0..3usize {
        let k = &l[t * 5..t * 5 + 5];
        let r = at(&m, "R", t * 40_960);
        let xn = at(&m, "xn", t * 40_960);
        let lo = at(&m, "lo", t * 1280);
        let gated = at(&m, "parts", t * 10 * 2560 * 4);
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
    // the whole window: 1..=8 rows; none beyond max_t
    assert!(plan_head_mix(&m, &g, &w, &sm120(GrVariant::Staged), mixed_base, 8).is_ok());
    assert!(plan_head_mix(&m, &g, &w, &sm120(GrVariant::Staged), mixed_base, 9).is_err());
    assert!(plan_head_mix(&m, &g, &w, &sm120(GrVariant::Staged), mixed_base, 0).is_err());
    let mut non_native = sm120(GrVariant::Staged);
    non_native.native_mmvf = false;
    assert!(matches!(
        plan_head_mix(&m, &g, &w, &non_native, mixed_base, 1),
        Err(Error::InvalidDriverValue(s)) if s.contains("head")
    ));
}

// ------------------------------------------------------------------------------------ PLE
fn ple_addrs(key: PleKey) -> PleAddrs {
    PleAddrs {
        key,
        value: 0x5000_0000,
        norm_key: 0x5100_0000,
        norm_query: 0x5200_0000,
        norm_conv: 0x5300_0000,
        conv1d: 0x5400_0000,
        scratch: 0x6000_0000,
        history: 0x6100_0000,
    }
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

#[test]
fn ple_row_with_a_bf16_key_follows_ple_block_native_order() {
    let m = arena();
    let g = test_geometry();
    let a = ple_addrs(PleKey::Bf16(0x7000_0000));
    let l = plan_ple_row(&m, &g, &sm120(GrVariant::Staged), &PleConfig::mode17(), &a, 2).unwrap();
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
    let r = at(&m, "R", 2 * 40_960);
    let emb = at(&m, "ple", 2 * 10_240);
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
    assert_eq!((l[5].grid, l[5].block), ([4, 1, 1], [512, 1, 1]));
    assert_eq!(l[5].args, vec![A::P(s + 40_960), A::P(s + 81_920), A::P(s + 215_040), A::F32(1.0 / 2560f32.sqrt())]);
    assert_eq!((l[6].grid, l[6].block), ([40, 1, 1], [256, 1, 1]));
    assert_eq!(l[6].args, vec![A::P(s + 204_800), A::P(s + 215_040), A::P(s + 122_880), A::I32(1)]);
    assert_eq!(l[7].args, vec![A::P(s + 122_880), A::P(0x5300_0000), A::P(s + 81_920)]);
    // conv + residual: hidden = Rt in place
    assert_eq!(
        l[8].args,
        vec![A::P(0x6100_0000), A::P(s + 81_920), A::P(0x5400_0000), A::P(r), A::P(s + 122_880), A::P(s + 163_840), A::I32(1)]
    );
    assert_eq!((l[8].grid, l[8].block), ([40, 1, 1], [256, 1, 1]));
    // history advance reads the normalized row from the workspace
    assert_eq!(l[9].args, vec![A::P(0x6100_0000), A::P(s + 81_920), A::I32(1)]);
    assert_eq!((l[9].grid, l[9].block), ([40, 1, 1], [256, 1, 1]));
    for launch in &l[3..] {
        assert!(std::ptr::eq(launch.asset, &PLE_BATCH));
    }
}

#[test]
fn ple_row_with_a_native_key_quantizes_into_the_arena_and_runs_mmvq() {
    let m = arena();
    let g = test_geometry();
    let a = ple_addrs(PleKey::Native { ty: 42, data: 0x7100_0000 });
    let l = plan_ple_row(&m, &g, &sm120(GrVariant::Staged), &PleConfig::mode17(), &a, 0).unwrap();
    let names: Vec<&str> = l.iter().map(|x| x.entry).collect();
    assert_eq!(&names[..4], &["mtp_full_native_write", "head_quant", "head_n42_s1", "mtp_full_mmvf256"]);
    assert_eq!(l.len(), 11);
    let q8 = at(&m, "xq", 0);
    let emb = at(&m, "ple", 0);
    assert_eq!(l[1].args, vec![A::P(emb), A::P(q8), A::I32(2560)]);
    // 2560 / 64 = 40 blocks < 64 per iteration: the "small" layout, 4 rows per block
    assert_eq!((l[2].grid, l[2].block), ([2560, 1, 1], [32, 4, 1]));
    assert_eq!(
        l[2].args,
        vec![A::P(0x7100_0000), A::P(q8), A::P(0x6000_0000), A::I32(2560), A::I32(10_240)]
    );
    // an unsupported native key type fails closed
    let bad = ple_addrs(PleKey::Native { ty: 14, data: 1 });
    assert_eq!(
        plan_ple_row(&m, &g, &sm120(GrVariant::Staged), &PleConfig::mode17(), &bad, 0).unwrap_err(),
        Error::UnsupportedQwenOperation
    );
}

#[test]
fn ple_layer1_walks_the_group_rows_in_order_and_fails_closed_on_policy() {
    let m = arena();
    let g = test_geometry();
    let a = ple_addrs(PleKey::Bf16(0x7000_0000));
    let c = sm120(GrVariant::Staged);
    let out = plan_ple_layer1(&m, &g, &c, &PleConfig::mode17(), &a, rows(4, 7, 1)).unwrap();
    assert_eq!(out.iter().map(|(t, _)| *t).collect::<Vec<_>>(), [4, 5, 6]);
    assert!(out.iter().all(|(_, l)| l.len() == 10));
    let mut legacy = PleConfig::mode17();
    legacy.native_postops = false;
    assert!(matches!(
        plan_ple_layer1(&m, &g, &c, &legacy, &a, rows(0, 1, 0)),
        Err(Error::InvalidDriverValue(s)) if s.contains("ple_layer1")
    ));
    legacy = PleConfig::mode17();
    legacy.native_value_bf16 = false;
    assert!(plan_ple_row(&m, &g, &c, &legacy, &a, 0).is_err());
    assert!(plan_ple_row(&m, &g, &c, &PleConfig::mode17(), &a, 8).is_err());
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
