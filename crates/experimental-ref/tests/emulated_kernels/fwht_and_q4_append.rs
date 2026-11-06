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

#[test]
fn q4_0_append_batch_and_gather_match_the_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["q4"];
    let table = [2i32, -1, 0];
    let rows = 3 * S.rows_per_page();
    let (ks, vs) = cells(21, 12, 3.0);
    let all_k: Vec<f32> = ks.concat();
    let all_v: Vec<f32> = vs.concat();
    assert_eq!(input_fnv(&all_k, &all_v) as i64, f["input_fnv"].as_i64().unwrap());

    let mut pools = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
    let mut host = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
    for pos in 0..12 {
        let (k, v) = (rotate(&ks[pos]), rotate(&vs[pos]));
        cache::append_cell(
            KvFormat::Q4_0,
            &mut pools,
            Some(&mut host),
            &table,
            pos as i64,
            &k,
            &v,
            &S,
            C,
        )
        .unwrap();
    }
    assert_hex_eq("k", &pools.k_q4, &f["k"]);
    assert_hex_eq("v", &pools.v_q4, &f["v"]);
    assert_hex_eq("host_k", &host.k_q4, &f["host_k"]);
    assert_hex_eq("host_v", &host.v_q4, &f["host_v"]);

    // the prompt path: 6 cells from position 3, host copy and staging pool
    let mut g = Lcg::new(31);
    let big_k: Vec<f32> = (0..6 * 512).map(|_| g.soft() * 3.0).collect();
    let big_v: Vec<f32> = (0..6 * 512).map(|_| g.soft() * 3.0).collect();
    assert_eq!(input_fnv(&big_k, &big_v) as i64, f["batch_input_fnv"].as_i64().unwrap());
    let (kr, vr) = (rotate(&big_k), rotate(&big_v));
    let mut batch = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
    let mut bhost = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
    for t in 0..6 {
        cache::append_cell(
            KvFormat::Q4_0,
            &mut batch,
            Some(&mut bhost),
            &table,
            3 + t as i64,
            &kr[t * 512..(t + 1) * 512],
            &vr[t * 512..(t + 1) * 512],
            &S,
            C,
        )
        .unwrap();
    }
    assert_hex_eq("batch_k", &batch.k_q4, &f["batch_k"]);
    assert_hex_eq("batch_v", &batch.v_q4, &f["batch_v"]);
    assert_hex_eq("batch_host_k", &bhost.k_q4, &f["batch_host_k"]);
    assert_hex_eq("batch_host_v", &bhost.v_q4, &f["batch_host_v"]);
    // the staging pool has the identity layout of the host copy and receives every cell
    assert_hex_eq("batch_stage_k", &bhost.k_q4, &f["batch_stage_k"]);
    assert_hex_eq("batch_stage_v", &bhost.v_q4, &f["batch_stage_v"]);

    let ids = [0i32, 1, 3, 8, 10, 11];
    assert_hex_eq(
        "gather_k",
        &u16_bytes(&cache::gather_q4(&pools.k_q4, &table, &ids, &S).unwrap()),
        &f["gather_k"],
    );
    assert_hex_eq(
        "gather_v",
        &u16_bytes(&cache::gather_q4(&pools.v_q4, &table, &ids, &S).unwrap()),
        &f["gather_v"],
    );
}
