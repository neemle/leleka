//! Tests of the KV cache CPU twin: Q4 round trip within half a step in the rotated domain, the streaming write rule
//! (host always, VRAM only when resident), K8V4 composition, and refusal of fp16 and bad geometry.

use super::*;
use crate::fwht;

const S: QsaShapes = QsaShapes::real();

fn cell(seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..512)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

fn identity_table(pages: usize) -> Vec<i32> {
    (0..pages as i32).collect()
}

#[test]
fn q4_round_trip_stays_within_half_a_step_in_the_rotated_domain() {
    let pages = 4;
    let rows = pages as u64 * S.rows_per_page();
    let mut pools = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
    let table = identity_table(pages);
    let mut k = cell(1, 4.0);
    let mut v = cell(2, 4.0);
    fwht::fwht256_rows_in_place(&mut k);
    fwht::fwht256_rows_in_place(&mut v);
    let target = PoolTarget { pools: &mut pools, host: None };
    append_cell(
        KvFormat::Q4_0,
        target,
        CellAt { page_table: &table, position: 5, shapes: &S },
        CellKv { k: &k, v: &v },
        Contraction::Separate,
    )
    .unwrap();
    let back = dequant_q4(&pools.k_q4, &table, &[5], &S).unwrap();
    for (i, (a, b)) in back.iter().zip(&k).enumerate() {
        let blk = i / 32;
        let amax = k[blk * 32..blk * 32 + 32].iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!((a - b).abs() <= amax / 8.0 * 1.01 + 1e-6, "{i}: {a} {b}");
    }
    // nothing else was written
    let gather = gather_q4(&pools.k_q4, &table, &[5], &S).unwrap();
    assert_eq!(gather.len(), 512);
    let zero_cell = dequant_q4(&pools.k_q4, &table, &[0], &S).unwrap();
    assert!(zero_cell.iter().all(|x| *x == 0.0));
}

#[test]
fn streaming_write_rule_host_always_vram_only_when_resident() {
    let pages = 4;
    let rows = pages as u64 * S.rows_per_page();
    let mut pools = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    let mut host = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    let table = vec![-1, 0, -1, 1]; // blocks 0 and 2 not resident
    let k = cell(3, 2.0);
    let v = cell(4, 2.0);
    for pos in 0..16 {
        let target = PoolTarget { pools: &mut pools, host: Some(&mut host) };
        let at = CellAt { page_table: &table, position: pos, shapes: &S };
        append_cell(KvFormat::Int8, target, at, CellKv { k: &k, v: &v }, Contraction::Fused).unwrap();
    }
    assert!(host.k_q.iter().any(|b| *b != 0));
    // resident slots (pages 0 and 1 of the VRAM pool) hold blocks 1 and 3, the rest is untouched
    let row_bytes = 256;
    let slot_rows = |p: usize| (p as u64 * S.rows_per_page()) as usize * row_bytes;
    let per_page = S.rows_per_page() as usize * row_bytes;
    assert_eq!(pools.k_q[slot_rows(0)..slot_rows(0) + per_page], host.k_q[slot_rows(1)..slot_rows(1) + per_page]);
    assert_eq!(pools.k_q[slot_rows(1)..slot_rows(1) + per_page], host.k_q[slot_rows(3)..slot_rows(3) + per_page]);
    assert!(pools.k_q[slot_rows(2)..].iter().all(|b| *b == 0));
}

#[test]
fn k8v4_composition_writes_int8_k_and_q4_v_only() {
    let rows = 2 * S.rows_per_page();
    let mut pools = PoolSet::new(KvFormat::K8V4, &S, rows).unwrap();
    let table = identity_table(2);
    let k = cell(5, 3.0);
    let mut v = cell(6, 3.0);
    fwht::fwht256_rows_in_place(&mut v);
    let target = PoolTarget { pools: &mut pools, host: None };
    append_cell(
        KvFormat::K8V4,
        target,
        CellAt { page_table: &table, position: 0, shapes: &S },
        CellKv { k: &k, v: &v },
        Contraction::Fused,
    )
    .unwrap();
    assert!(pools.k_q.iter().any(|b| *b != 0) && pools.v_q4.iter().any(|b| *b != 0));
    assert!(pools.v_q.is_empty() && pools.k_q4.is_empty());
    let kd = dequant_q8(&pools.k_q, &pools.k_scale, &table, &[0], &S).unwrap();
    for (a, b) in kd.iter().zip(&k) {
        assert!((a - b).abs() < 0.05, "{a} {b}");
    }
}

#[test]
fn fp16_is_refused_and_geometry_is_checked() {
    assert_eq!(PoolSet::new(KvFormat::Fp16, &S, 4), Err(CacheError::UnsupportedFormat));
    let mut bad = S;
    bad.head_dim = 128;
    let mut p = PoolSet::new(KvFormat::Q4_0, &S, 8).unwrap();
    let target = PoolTarget { pools: &mut p, host: None };
    let at = CellAt { page_table: &[0, 1], position: 0, shapes: &bad };
    let kv = CellKv { k: &[0.0; 256], v: &[0.0; 256] };
    assert_eq!(append_cell(KvFormat::Q4_0, target, at, kv, Contraction::Fused), Err(CacheError::Geometry));
}
