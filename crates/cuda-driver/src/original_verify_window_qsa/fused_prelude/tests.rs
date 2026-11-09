//! Unit tests of the fused QSA prelude plans (the recorded window sequence is tested in the planner tests).

use super::*;

fn binding() -> OriginalVerifyQsaKvBinding {
    OriginalVerifyQsaKvBinding {
        resident: [0x10, 0x20, 0x30, 0x40],
        table: 0x50,
        host: [0x60, 0x70, 0x80, 0x90],
        resolver: [0; 7],
        slots: 8192,
        pooled: 0xa0,
        pooled_bytes: 1026 * 512,
        dead: 0xb0,
        dead_bytes: 512,
    }
}
fn words(l: &Launch) -> &[u64] {
    match l.args.as_slice() {
        [A::Words(w)] => w,
        other => panic!("one by-value struct expected, got {other:?}"),
    }
}
fn image() -> IndexImage {
    IndexImage {
        tail: 0x1000,
        dead: 0x2000,
        pooled: 0x3000,
        block_pos: 0x4000,
        gamma: 0x5000,
        positions: 0,
        rope: IndexRope {
            theta_scale: 0.75,
            freq_scale: 1.0,
            corr_low: 2.0,
            corr_high: 3.0,
            ext_factor: 0.5,
            magnitude: 1.25,
        },
    }
}

#[test]
fn the_kv_rows_launch_is_one_cta_per_row_kind_and_head_with_the_literal_pools() {
    let ops = KvRowsOperands { step: 0x100, kcur: 0x200, vcur: 0x300, rows: 5 };
    let l = plan_kv_rows(&binding(), ops, KvRowsShape { kv_heads: 2, head_dim: 256, page_size: 4 }).unwrap();
    assert_eq!((l.entry, l.grid, l.block, l.shared, l.cluster), (E_KV_ROWS, [20, 1, 1], [256, 1, 1], 0, 0));
    let w = words(&l);
    assert_eq!(w.len(), 15, "KvRowsArgs of the .cu: 12 addresses and 6 i32");
    assert_eq!(&w[..9], &[0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90]);
    assert_eq!(&w[9..12], &[0x100, 0x200, 0x300]);
    // kv_heads, head_dim | page_size, step_stride | cur_stride, rows
    assert_eq!(&w[12..], &[2 | 256 << 32, 4 | 4 << 32, 512 | 5 << 32]);
}

#[test]
fn the_index_rows_launch_is_one_cta_and_carries_the_literal_append_operands() {
    let ops = IndexRowsOperands { raw: 0x10, step: 0x20, snapshot: 0x30, rows: 3, max_cells: 4096 };
    let l = plan_index_rows(&image(), ops).unwrap();
    assert_eq!((l.entry, l.grid, l.block, l.shared, l.cluster), (E_INDEX_ROWS, [1, 1, 1], [256, 1, 1], 0, 0));
    let w = words(&l);
    assert_eq!(w.len(), 15, "IndexRowsArgs of the .cu: 11 words and 8 floats");
    assert_eq!(&w[..11], &[0x10, 0x20, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0, 0x30, 3, 4096]);
    let f = |x: f32| u64::from(x.to_bits());
    assert_eq!(w[11], f(1e-6) | f(0.75) << 32);
    assert_eq!(&w[12..], &[f(1.0) | f(2.0) << 32, f(3.0) | f(0.5) << 32, f(1.25)]);
}

#[test]
fn degenerate_shapes_are_refused() {
    let shape = KvRowsShape { kv_heads: 2, head_dim: 256, page_size: 4 };
    let ok = KvRowsOperands { step: 1, kcur: 2, vcur: 3, rows: 1 };
    assert!(plan_kv_rows(&binding(), ok, shape).is_ok());
    assert!(plan_kv_rows(&binding(), KvRowsOperands { rows: 0, ..ok }, shape).is_err());
    assert!(plan_kv_rows(&binding(), ok, KvRowsShape { head_dim: 100, ..shape }).is_err());
    assert!(plan_kv_rows(&binding(), ok, KvRowsShape { kv_heads: 0, ..shape }).is_err());
    let rows = IndexRowsOperands { raw: 1, step: 2, snapshot: 0, rows: 1, max_cells: 8 };
    assert!(plan_index_rows(&image(), rows).is_ok());
    assert!(plan_index_rows(&image(), IndexRowsOperands { rows: 0, ..rows }).is_err());
    assert!(plan_index_rows(&image(), IndexRowsOperands { max_cells: 0, ..rows }).is_err());
    assert!(index_dim_supported(128) && !index_dim_supported(64));
}

#[test]
fn the_cuda_sources_declare_the_entries_and_the_argument_structs_the_plans_fill() {
    let kv = include_str!("../../original_verify_window_qsa_kv_rows.cu");
    let index = include_str!("../../original_verify_window_qsa_index_rows.cu");
    assert!(kv.contains(&format!("__launch_bounds__(THREADS) {E_KV_ROWS}(KvRowsArgs a)")));
    assert!(index.contains(&format!("__launch_bounds__(THREADS) {E_INDEX_ROWS}(IndexRowsArgs a)")));
    assert!(kv.contains("constexpr int THREADS = 256;") && index.contains("THREADS = 256;"));
    assert!(index.contains("D = 128") && kv.contains("KV_GROUP = 64"));
    // the precise recipe has no fast math; the indexer recipe is the one of the Original indexer
    assert!(kv.contains("--ftz=false") && index.contains("--use_fast_math"));
}

#[test]
fn the_modules_load_only_with_the_switch_and_a_missing_seal_fails_closed() {
    assert!(assets(false).is_empty());
    let on = assets(true);
    assert!(on.iter().any(|a| std::ptr::eq(*a, &KV_ROWS)) && on.iter().any(|a| std::ptr::eq(*a, &INDEX_ROWS)));
    assert!(!resolve(false));
    for spec in [&KV_ROWS, &INDEX_ROWS] {
        if spec.sealed().is_ok() {
            spec.assert_sealed_and_fail_closed();
        } else {
            // no PTX was built yet: refused by the asset's own text, and the switch stays off
            assert_eq!(spec.sealed(), Err(Error::InvalidDriverValue(spec.unsealed)));
            assert!(!sealed() && !resolve(true));
        }
    }
    assert_eq!(resolve(true), sealed());
}
