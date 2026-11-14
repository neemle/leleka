//! `plan_head_mix_multi` (`LELEKA_SM120_HEAD_MIX_MULTI`): the final mixer of the window as one multi-token hc read over
//! the head weights, with the addresses the per-token path used.

use super::{
    Error, GrVariant, HcAddrs, HcHalf, HeadAddrs, Launch, Rows, arena, at, plan_hc_read, plan_head_mix,
    plan_head_mix_multi, rows, sm120, test_geometry, window, words,
};

const MIXED_BASE: u64 = 0x9999_0000;
const HEAD: HeadAddrs = HeadAddrs { norm: 0xA000, down: 0xB000, up: 0xC000 };

/// The words of row `k` in the `GrMulti` struct: `FusedGrArgs` is 14 words.
fn row_words(w: &[u64], k: usize) -> &[u64] {
    &w[k * 14..(k + 1) * 14]
}

#[test]
fn the_head_mix_is_one_layer_style_read_whatever_the_window_width() {
    let m = arena();
    let g = test_geometry();
    let cfg = sm120(GrVariant::Staged);
    for rows in 1..=8usize {
        let multi = plan_head_mix_multi(window(&m, &g, &cfg), &HEAD, MIXED_BASE, rows).unwrap();
        let per_token = plan_head_mix(window(&m, &g, &cfg), &HEAD, MIXED_BASE, rows).unwrap();
        assert_eq!(per_token.len(), 5 * rows);
        // the same kernels and chunking as a layer's read of `rows` rows (the head weights, no pending write)
        let hc = HcAddrs { norm: HEAD.norm, down: HEAD.down, up: HEAD.up, inject: 0 };
        let read = plan_hc_read(window(&m, &g, &cfg), &hc, HcHalf::Ffn, false, rows_of(0, rows)).unwrap().launches();
        let entries = |l: &[Launch]| l.iter().map(|x| (x.entry, x.grid, x.block, x.shared)).collect::<Vec<_>>();
        assert_eq!(entries(&multi), entries(&read), "rows {rows}");
        assert!(multi.len() < per_token.len(), "rows {rows}: {} against {}", multi.len(), per_token.len());
    }
}

#[test]
fn the_chain_kernels_of_the_layers_take_the_head_mix_too() {
    use super::super::super::chain::{self, ChainFlags};
    let m = arena();
    let g = test_geometry();
    let cfg = sm120(GrVariant::Staged);
    let launches = chain::with_flags(ChainFlags { gr: true, ..ChainFlags::default() }, || {
        plan_head_mix_multi(window(&m, &g, &cfg), &HEAD, MIXED_BASE, 4).unwrap()
    });
    let entries: Vec<&str> = launches.iter().map(|l| l.entry).collect();
    assert_eq!(entries.first(), Some(&chain::E_GR_SPLIT));
    assert!(entries.last().is_some_and(|e| e.starts_with("chain_gr_up")), "{entries:?}");
    assert_eq!(launches.len(), 3, "norm, one down launch of four tokens, up: {entries:?}");
    // the split norm is one block a token and stream, the down kernel reads the same 4 xn rows
    assert_eq!(launches[0].grid, [4, 4, 1]);
}

#[test]
fn each_row_reads_its_residual_and_writes_its_mixed_row_with_no_pending_write() {
    let m = arena();
    let g = test_geometry();
    let l = plan_head_mix_multi(window(&m, &g, &sm120(GrVariant::Staged)), &HEAD, MIXED_BASE, 3).unwrap();
    let w = words(&l[0]);
    assert_eq!(w.len(), 114);
    for k in 0..3usize {
        let a = row_words(w, k);
        let r = at(&m, "R", k * 40_960);
        assert_eq!((a[0], a[1]), (r, r), "row {k}: in place");
        assert_eq!(a[2], 0, "row {k}: apply = false, the final write was its own launch");
        assert_eq!((a[3], a[4], a[8], a[12]), (0, 0, 0, 0), "row {k}: no bo_prev, inj_prev, inject, inject_out");
        assert_eq!((a[5], a[6], a[7]), (HEAD.norm, HEAD.down, HEAD.up));
        assert_eq!(a[9], u64::from(1e-6f32.to_bits()));
        assert_eq!((a[10], a[11]), (at(&m, "lo", k * 1280), at(&m, "rs", k * 16)));
        assert_eq!(a[13], MIXED_BASE + (k * 10_240) as u64, "row {k}: the head rows' mixed buffer");
    }
    assert_eq!(w[14 * 8], at(&m, "xn", 0));
    assert_eq!(w[14 * 8 + 1], 3);
    // the rows after the window are untouched
    assert!(w[14 * 3..14 * 8].iter().all(|x| *x == 0));
}

#[test]
fn the_same_bounds_and_refusals_as_the_per_token_head_mix() {
    let m = arena();
    let g = test_geometry();
    assert!(plan_head_mix_multi(window(&m, &g, &sm120(GrVariant::Staged)), &HEAD, MIXED_BASE, 8).is_ok());
    assert!(plan_head_mix_multi(window(&m, &g, &sm120(GrVariant::Staged)), &HEAD, MIXED_BASE, 9).is_err());
    assert!(plan_head_mix_multi(window(&m, &g, &sm120(GrVariant::Staged)), &HEAD, MIXED_BASE, 0).is_err());
    let mut non_native = sm120(GrVariant::Staged);
    non_native.native_mmvf = false;
    assert!(matches!(
        plan_head_mix_multi(window(&m, &g, &non_native), &HEAD, MIXED_BASE, 1),
        Err(Error::InvalidDriverValue(s)) if s.contains("head")
    ));
}

fn rows_of(begin: usize, end: usize) -> Rows {
    rows(begin, end, 0)
}
