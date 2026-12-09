//! Tests of tests by topic (moved out of the test file by STRA-338):
//! the_tiled_down_projection_covers_every_row_and_token_with_four_two_token_tile_buffers,
//! assets_are_pinned_and_export_every_named_entry, struct_layout_constants_match_fused_gr_args,
//! down_chunk_on_big_cards_runs_the_2560_tile_with_all_eight_tokens ....

use super::{
    A, ARGS_WORDS, E_DOWN1280, E_DOWN2560, E_NORM, E_SPLIT, E_STAGED, E_UP, Error, GR_FUSED, GR_POST, GrVariant,
    HcHalf, HcReadPlan, Launch, LayoutMap, MULTI_WORDS, T_WORD, XN_WORD, arena, assets, at, entry_declared, from_card,
    plan_final_write, plan_hc_read, rows, shared_attributes, sm120, test_geometry, weights, window, words,
};

#[test]
fn the_tiled_down_projection_covers_every_row_and_token_with_four_two_token_tile_buffers() {
    use super::flash_hc;
    use super::super::*;
    for tokens in 1..=8usize {
        let (grid, shared) = tiled_down_geometry(flash_hc(), tokens);
        assert_eq!(grid[0], 41, "41 blocks of 8 rows cover the 320 down rows and the 4 inject rows");
        assert_eq!(grid[0] as usize * 8, 328);
        assert_eq!(
            grid[1] as usize * 2 >= tokens && (grid[1] as usize - 1) * 2 < tokens,
            true,
            "{tokens} tokens in {} groups of two",
            grid[1]
        );
        assert_eq!(shared, 4 * tokens.min(2) as u32 * 5120);
        assert!(shared <= 40_960);
    }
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
    let c = from_card(GrVariant::Staged, (7, 5), 65_536, 49_152);
    assert_eq!(c.tile, 1280);
    assert_eq!(c.attr_down, Some(8 * 1280 * 4)); // 40960 fits
    assert_eq!(c.attr_staged, Some(65_536)); // 81920 > opt-in -> opt-in
    assert_eq!(c.chunk_plain, 8); // 65536 / 5120 = 12 -> 8
    assert_eq!(c.chunk_staged, 6); // 65536 / 10240 = 6 ("sm_75 carries 6 tokens")
}

#[test]
fn down_chunk_below_volta_uses_the_per_block_limit_and_never_less_than_one_token() {
    // sm_61 reports no usable opt-in: per-block limit 48 KiB
    let c = from_card(GrVariant::Plain, (6, 1), 0, 49_152);
    assert_eq!(c.tile, 2560);
    assert_eq!((c.chunk_plain, c.chunk_staged), (4, 4)); // 49152 / 10240
    assert_eq!((c.attr_down, c.attr_staged), (None, None));
    // sm_60 answers a 64 KiB opt-in it does not keep: the limit is still per block
    let c60 = from_card(GrVariant::Plain, (6, 0), 65_536, 49_152);
    assert_eq!(c60.usable_shared, 49_152);
    assert_eq!(c60.chunk_plain, 4);
    assert_eq!((c60.attr_down, c60.attr_staged), (None, None));
    // a card that cannot hold one token still reports a chunk of 1 (the launch is then refused)
    let tiny = from_card(GrVariant::Plain, (6, 1), 0, 4096);
    assert_eq!((tiny.chunk_plain, tiny.chunk_staged), (1, 1));
    let m = arena();
    assert_eq!(
        plan_hc_read(window(&m, &test_geometry(), &tiny), &weights(), HcHalf::Attention, false, rows(0, 2, 0))
            .unwrap_err(),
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
    let turing = shared_attributes(&from_card(GrVariant::Staged, (7, 5), 65_536, 49_152));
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
/// The three launch kinds of a staged eight-row read, and the multi-struct all three carry.
fn assert_staged_read_launch_kinds(plan: &HcReadPlan) -> Vec<u64> {
    // norm: split, one block per token and stream
    assert_eq!(
        (plan.norm.entry, plan.norm.grid, plan.norm.block, plan.norm.shared),
        (E_SPLIT, [8, 4, 1], [256, 1, 1], 0)
    );
    // down: ONE launch, 41 blocks, dynamic shared = 8 tokens * 2 * 1280 * 4
    assert_eq!(plan.down.len(), 1);
    let d = &plan.down[0];
    assert_eq!((d.entry, d.grid, d.block, d.shared), (E_STAGED, [41, 1, 1], [256, 1, 1], 81_920));
    // up: 160 blocks of 16 columns
    assert_eq!((plan.up.entry, plan.up.grid, plan.up.block, plan.up.shared), (E_UP, [160, 1, 1], [256, 1, 1], 0));
    let full = words(&plan.norm).to_vec();
    assert_eq!(words(&plan.up), &full[..]);
    assert_eq!(words(d), &full[..]);
    full
}

#[test]
fn staged_read_of_eight_rows_is_three_launch_kinds_with_the_multi_struct() {
    let m = arena();
    let g = test_geometry();
    let w = weights();
    let plan =
        plan_hc_read(window(&m, &g, &sm120(GrVariant::Staged)), &w, HcHalf::Attention, true, rows(0, 8, 0)).unwrap();
    let full = assert_staged_read_launch_kinds(&plan);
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
    let plan =
        plan_hc_read(window(&m, &g, &sm120(GrVariant::Staged)), &weights(), HcHalf::Ffn, false, rows(0, 1, 0)).unwrap();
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
    let g1 =
        plan_hc_read(window(&m, &g, &sm120(GrVariant::Staged)), &weights(), HcHalf::Ffn, true, rows(4, 7, 1)).unwrap();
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
    let plain =
        plan_hc_read(window(&m, &g, &sm120(GrVariant::Plain)), &weights(), HcHalf::Attention, false, rows(0, 5, 0))
            .unwrap();
    assert_eq!((plain.norm.entry, plain.norm.grid), (E_NORM, [5, 1, 1]));
    assert_eq!((plain.down[0].entry, plain.down[0].shared), (E_DOWN2560, 5 * 2560 * 4));
    let split =
        plan_hc_read(window(&m, &g, &sm120(GrVariant::Split)), &weights(), HcHalf::Attention, false, rows(0, 5, 0))
            .unwrap();
    assert_eq!((split.norm.entry, split.norm.grid), (E_SPLIT, [5, 4, 1]));
    assert_eq!(split.down[0].entry, E_DOWN2560);
    let turing = from_card(GrVariant::Plain, (7, 5), 65_536, 49_152);
    let t = plan_hc_read(window(&m, &g, &turing), &weights(), HcHalf::Attention, false, rows(0, 8, 0)).unwrap();
    assert_eq!((t.down[0].entry, t.down[0].shared), (E_DOWN1280, 8 * 1280 * 4));
}

#[test]
fn down_projection_is_chunked_by_the_card_capacity() {
    let m = arena();
    let g = test_geometry();
    let turing = from_card(GrVariant::Staged, (7, 5), 65_536, 49_152);
    let plan = plan_hc_read(window(&m, &g, &turing), &weights(), HcHalf::Attention, true, rows(0, 8, 0)).unwrap();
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
    assert!(plan_hc_read(window(&m, &g, &c), &w, HcHalf::Attention, false, rows(3, 3, 0)).is_err());
    assert!(plan_hc_read(window(&m, &g, &c), &w, HcHalf::Attention, false, rows(0, 9, 0)).is_err());
    assert!(plan_hc_read(window(&m, &g, &c), &w, HcHalf::Attention, false, rows(7, 9, 1)).is_err());
    let mut odd = g;
    odd.hc = 8;
    assert_eq!(
        plan_hc_read(window(&m, &odd, &c), &w, HcHalf::Attention, false, rows(0, 1, 0)).unwrap_err(),
        Error::InvalidQwenShape
    );
    // every T = 1..=8 and both groups of the split window plan
    for t in 1..=8usize {
        let first = (t + 1) / 2;
        let groups = if t >= 2 { vec![(0, first), (first, t)] } else { vec![(0, t)] };
        for (gi, (b, e)) in groups.into_iter().enumerate() {
            let plan = plan_hc_read(window(&m, &g, &c), &w, HcHalf::Attention, true, rows(b, e, gi)).unwrap();
            assert_eq!(words(&plan.up)[113], (e - b) as u64);
            assert_eq!(plan.norm.grid[0], (e - b) as u32);
        }
    }
}

// ----------------------------------------------------------------------------- final write
/// One final-write launch of row `t`: native post, in place on `R`.
fn assert_final_write_launch(m: &LayoutMap, launch: &Launch, t: usize) {
    assert!(std::ptr::eq(launch.asset, &GR_POST));
    assert_eq!(
        (launch.entry, launch.grid, launch.block, launch.shared),
        ("mtp_full_native_write", [40, 1, 1], [256, 1, 1], 0)
    );
    assert_eq!(
        launch.args,
        vec![
            A::P(at(m, "R", t * 40_960)),
            A::P(at(m, "bo", t * 10_240)),
            A::P(at(m, "inj2", t * 16)),
            A::P(at(m, "R", t * 40_960)),
            A::I32(2560),
            A::I32(4),
            A::F32(0.25),
        ]
    );
}

#[test]
fn final_write_is_native_post_in_place_per_row() {
    let m = arena();
    let g = test_geometry();
    let l = plan_final_write(&m, &g, &sm120(GrVariant::Staged), rows(2, 5, 0)).unwrap();
    assert_eq!(l.len(), 3);
    for (i, launch) in l.iter().enumerate() {
        assert_final_write_launch(&m, launch, 2 + i);
    }
    let mut non_native = sm120(GrVariant::Staged);
    non_native.native_mmvf = false;
    assert!(matches!(
        plan_final_write(&m, &g, &non_native, rows(0, 1, 0)),
        Err(Error::InvalidDriverValue(s)) if s.contains("final_write")
    ));
}
