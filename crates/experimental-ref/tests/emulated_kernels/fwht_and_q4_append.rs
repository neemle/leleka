//! The FWHT kernel and the q4_0 append, batch and gather kernels against the reference.

#[allow(unused_imports)]
use super::*;

#[test]
fn fwht_kernel_matches_the_reference_bit_for_bit() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["fwht"];
    let mut g = Lcg::new(11);
    let scale = [1.0f32, 20.0, 0.02];
    let rows = f["rows"].as_u64().unwrap() as usize;
    let mut input = Vec::new();
    for r in 0..rows {
        for _ in 0..256 {
            input.push(g.soft() * scale[r % 3]);
        }
    }
    assert_eq!(fnv1a(&f32_bytes(&input)) as i64, f["input_fnv"].as_i64().unwrap());
    assert_hex_eq("fwht", &f32_bytes(&rotate(&input)), &f["out"]);
}

const Q4_TABLE: [i32; 3] = [2, -1, 0];

fn q4_pool() -> PoolSet {
    PoolSet::new(KvFormat::Q4_0, &S, 3 * S.rows_per_page()).unwrap()
}

/// Twelve cells appended one by one with the streaming host copy; returns the pools and the host copy.
fn append_cells_one_by_one(f: &serde_json::Value, ks: &[Vec<f32>], vs: &[Vec<f32>]) -> (PoolSet, PoolSet) {
    assert_eq!(input_fnv(&ks.concat(), &vs.concat()) as i64, f["input_fnv"].as_i64().unwrap());
    let mut pools = q4_pool();
    let mut host = q4_pool();
    for pos in 0..12 {
        let (k, v) = (rotate(&ks[pos]), rotate(&vs[pos]));
        let target = PoolTarget { pools: &mut pools, host: Some(&mut host) };
        let at = CellAt { page_table: &Q4_TABLE, position: pos as i64, shapes: &S };
        cache::append_cell(KvFormat::Q4_0, target, at, CellKv { k: &k, v: &v }, C).unwrap();
    }
    (pools, host)
}

/// The prompt path: 6 cells from position 3, host copy and staging pool.
fn check_batch_path(f: &serde_json::Value) {
    let mut g = Lcg::new(31);
    let big_k: Vec<f32> = (0..6 * 512).map(|_| g.soft() * 3.0).collect();
    let big_v: Vec<f32> = (0..6 * 512).map(|_| g.soft() * 3.0).collect();
    assert_eq!(input_fnv(&big_k, &big_v) as i64, f["batch_input_fnv"].as_i64().unwrap());
    let (kr, vr) = (rotate(&big_k), rotate(&big_v));
    let mut batch = q4_pool();
    let mut bhost = q4_pool();
    for t in 0..6 {
        let (k, v) = (&kr[t * 512..(t + 1) * 512], &vr[t * 512..(t + 1) * 512]);
        let target = PoolTarget { pools: &mut batch, host: Some(&mut bhost) };
        let at = CellAt { page_table: &Q4_TABLE, position: 3 + t as i64, shapes: &S };
        cache::append_cell(KvFormat::Q4_0, target, at, CellKv { k, v }, C).unwrap();
    }
    assert_hex_eq("batch_k", &batch.k_q4, &f["batch_k"]);
    assert_hex_eq("batch_v", &batch.v_q4, &f["batch_v"]);
    assert_hex_eq("batch_host_k", &bhost.k_q4, &f["batch_host_k"]);
    assert_hex_eq("batch_host_v", &bhost.v_q4, &f["batch_host_v"]);
    // the staging pool has the identity layout of the host copy and receives every cell
    assert_hex_eq("batch_stage_k", &bhost.k_q4, &f["batch_stage_k"]);
    assert_hex_eq("batch_stage_v", &bhost.v_q4, &f["batch_stage_v"]);
}

#[test]
fn q4_0_append_batch_and_gather_match_the_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["q4"];
    let (ks, vs) = cells(21, 12, 3.0);
    let (pools, host) = append_cells_one_by_one(f, &ks, &vs);
    assert_hex_eq("k", &pools.k_q4, &f["k"]);
    assert_hex_eq("v", &pools.v_q4, &f["v"]);
    assert_hex_eq("host_k", &host.k_q4, &f["host_k"]);
    assert_hex_eq("host_v", &host.v_q4, &f["host_v"]);
    check_batch_path(f);
    let ids = [0i32, 1, 3, 8, 10, 11];
    assert_hex_eq("gather_k", &u16_bytes(&cache::gather_q4(&pools.k_q4, &Q4_TABLE, &ids, &S).unwrap()), &f["gather_k"]);
    assert_hex_eq("gather_v", &u16_bytes(&cache::gather_q4(&pools.v_q4, &Q4_TABLE, &ids, &S).unwrap()), &f["gather_v"]);
}
