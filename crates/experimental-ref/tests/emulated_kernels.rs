//! The literal experimental kernel text (`crates/cuda-driver/src/experimental_*.cu`), executed on the CPU by
//! `oracle/run_emulated_kernels.sh`, against the Rust references. The scenarios' inputs are regenerated here with
//! the mirrored generator, so a fixture/generator mismatch is caught by the input checksum first.

mod common;

use common::*;
use leleka_experimental_ref::{
    cache::{self, PoolSet},
    fwht,
    layout::{KvFormat, QsaShapes},
    q4_0::Contraction,
};

const S: QsaShapes = QsaShapes::real();
// the harness compiles with -ffp-contract=off: separate multiply and add
const C: Contraction = Contraction::Separate;

fn rotate(x: &[f32]) -> Vec<f32> {
    let mut v = x.to_vec();
    fwht::fwht256_rows_in_place(&mut v);
    v
}

fn input_fnv(k: &[f32], v: &[f32]) -> u64 {
    fnv1a(&f32_bytes(k)) ^ fnv1a(&f32_bytes(v)).wrapping_mul(31)
}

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

fn cells(seed: u64, n: usize, scale: f32) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut g = Lcg::new(seed);
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    for _ in 0..n {
        ks.push((0..512).map(|_| g.soft() * scale).collect::<Vec<_>>());
        vs.push((0..512).map(|_| g.soft() * scale).collect::<Vec<_>>());
    }
    (ks, vs)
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
        cache::append_cell(KvFormat::Q4_0, &mut pools, Some(&mut host), &table, pos as i64, &k, &v, &S, C).unwrap();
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
    assert_hex_eq("gather_k", &u16_bytes(&cache::gather_q4(&pools.k_q4, &table, &ids, &S).unwrap()), &f["gather_k"]);
    assert_hex_eq("gather_v", &u16_bytes(&cache::gather_q4(&pools.v_q4, &table, &ids, &S).unwrap()), &f["gather_v"]);
}

#[test]
fn int8_valueonly_and_k8v4_append_and_gather_match_the_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["q8"];
    let rows = 3 * S.rows_per_page();
    let (ks, vs) = cells(41, 12, 2.0);
    assert_eq!(input_fnv(&ks.concat(), &vs.concat()) as i64, f["input_fnv"].as_i64().unwrap());
    let table = [1i32, 2, 0];
    let stream = [2i32, -1, 0];
    let ids = [0i32, 1, 3, 8, 10, 11];

    // 1. INT8 K+V resident
    let mut p = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(KvFormat::Int8, &mut p, None, &table, pos as i64, &ks[pos], &vs[pos], &S, C).unwrap();
    }
    assert_hex_eq("int8_kq", &p.k_q, &f["int8_kq"]);
    assert_hex_eq("int8_vq", &p.v_q, &f["int8_vq"]);
    assert_hex_eq("int8_ks", &p.k_scale, &f["int8_ks"]);
    assert_hex_eq("int8_vs", &p.v_scale, &f["int8_vs"]);
    assert_hex_eq("int8_gather_k", &u16_bytes(&cache::gather_q8(&p.k_q, &p.k_scale, &table, &ids, &S).unwrap()), &f["int8_gather_k"]);
    assert_hex_eq("int8_gather_v", &u16_bytes(&cache::gather_q8(&p.v_q, &p.v_scale, &table, &ids, &S).unwrap()), &f["int8_gather_v"]);

    // 2. INT8 with the streaming host copy
    let mut sp = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    let mut sh = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(KvFormat::Int8, &mut sp, Some(&mut sh), &stream, pos as i64, &ks[pos], &vs[pos], &S, C).unwrap();
    }
    for (name, got) in [("stream_kq", &sp.k_q), ("stream_vq", &sp.v_q), ("stream_ks", &sp.k_scale), ("stream_vs", &sp.v_scale),
        ("stream_host_kq", &sh.k_q), ("stream_host_vq", &sh.v_q), ("stream_host_ks", &sh.k_scale), ("stream_host_vs", &sh.v_scale)] {
        assert_hex_eq(name, got, &f[name]);
    }

    // 3. V-only
    let mut vo = PoolSet::new(KvFormat::Int8Keyless, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(KvFormat::Int8Keyless, &mut vo, None, &table, pos as i64, &ks[pos], &vs[pos], &S, C).unwrap();
    }
    assert_hex_eq("vonly_vq", &vo.v_q, &f["vonly_vq"]);
    assert_hex_eq("vonly_vs", &vo.v_scale, &f["vonly_vs"]);

    // 4. K8V4
    let mut h = PoolSet::new(KvFormat::K8V4, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(KvFormat::K8V4, &mut h, None, &table, pos as i64, &ks[pos], &rotate(&vs[pos]), &S, C).unwrap();
    }
    assert_hex_eq("k8v4_kq", &h.k_q, &f["k8v4_kq"]);
    assert_hex_eq("k8v4_ks", &h.k_scale, &f["k8v4_ks"]);
    assert_hex_eq("k8v4_v4", &h.v_q4, &f["k8v4_v4"]);
    assert_hex_eq("k8v4_gather_k", &u16_bytes(&cache::gather_q8(&h.k_q, &h.k_scale, &table, &ids, &S).unwrap()), &f["k8v4_gather_k"]);
    assert_hex_eq("k8v4_gather_v", &u16_bytes(&cache::gather_q4(&h.v_q4, &table, &ids, &S).unwrap()), &f["k8v4_gather_v"]);
}

// ---------------------------------------------------------------------------------------- KV streaming

use leleka_experimental_ref::{
    kv_stream::{self, MissOrder, StreamMap},
    layout::StreamFormat,
};
use std::collections::BTreeSet;

fn host_byte(array: usize, i: usize) -> u8 {
    ((((i + array * 7919) as u32).wrapping_mul(2_654_435_761)) >> 24) as u8
}

fn state_hash(m: &StreamMap, placed: usize) -> u64 {
    let mut bytes = Vec::new();
    for v in [&m.page_table, &m.slot_block, &m.slot_stamp, &m.slot_ref] {
        bytes.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    bytes.extend(m.miss_slot[..placed].iter().flat_map(|x| x.to_le_bytes()));
    bytes.extend(m.ctl.iter().flat_map(|x| x.to_le_bytes()));
    fnv1a(&bytes)
}

#[test]
fn kv_stream_resolver_copy_and_ring_match_the_model() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["stream"];
    let (n_blocks, n_slots, cap, n_q, calls) = (1600usize, 1030usize, 76usize, 3usize, 45usize);
    let mut map = StreamMap::new(n_blocks, n_slots);
    assert_eq!(state_hash(&map, 0) as i64, f["reset_state_fnv"].as_i64().unwrap());

    let rows = S.rows_per_page();
    let mut host = PoolSet::new(KvFormat::Int8, &S, n_blocks as u64 * rows).unwrap();
    let mut slots = PoolSet::new(KvFormat::Int8, &S, n_slots as u64 * rows).unwrap();
    for (a, name) in ["k_q", "v_q", "k_scale", "v_scale"].iter().enumerate() {
        for (i, b) in host.array_mut(name).unwrap().iter_mut().enumerate() {
            *b = host_byte(a, i);
        }
    }

    let mut g = Lcg::new(51);
    let recorded = f["calls"].as_array().unwrap();
    assert_eq!(recorded.len(), calls);
    let mut seen_evictions = false;
    for (call, rec) in recorded.iter().enumerate() {
        let mut ids = vec![0i32; n_q * cap];
        let mut steps = vec![0i32; n_q * 4];
        for q in 0..n_q {
            let mut blocks = BTreeSet::new();
            while blocks.len() < cap / 4 {
                let b = if g.below(2) != 0 { g.below(n_blocks as u32) } else { (call as u32 * 7 + g.below(120)) % n_blocks as u32 };
                blocks.insert(b);
            }
            let mut w = 0;
            for b in blocks {
                for i in 0..4 {
                    ids[q * cap + w] = (b * 4 + i) as i32;
                    w += 1;
                }
            }
            steps[q * 4 + 3] = w as i32;
        }
        let order: Vec<i32> = rec["order"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
        let report = map.resolve(&ids, &steps, n_q, cap, 4, &MissOrder::Observed(order.clone())).unwrap();
        assert_eq!(report.placed, order.len(), "call {call}");
        map.copy_missed(&mut slots, &host, &S, StreamFormat::Int8);
        let ctl: Vec<i32> = rec["ctl"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
        assert_eq!(map.ctl.to_vec(), ctl, "ctl after call {call}");
        assert_eq!(state_hash(&map, report.placed) as i64, rec["state_fnv"].as_i64().unwrap(), "state after call {call}");
        assert!(map.is_consistent());
        seen_evictions |= map.resident_blocks() == n_slots;
    }
    assert!(seen_evictions, "the scenario must fill every slot so that later calls evict");
    for (name, key) in [("k_q", "slots_fnv_k_q"), ("v_q", "slots_fnv_v_q"), ("k_scale", "slots_fnv_k_scale"), ("v_scale", "slots_fnv_v_scale")] {
        assert_eq!(fnv1a(slots.array(name).unwrap()) as i64, f[key].as_i64().unwrap(), "{name}");
    }

    let ring: Vec<i64> = f["ring_table"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    assert_eq!(kv_stream::ring_table(37, 8).iter().map(|x| i64::from(*x)).collect::<Vec<_>>(), ring);
    assert_eq!(f["copy_u4_equal"].as_i64(), Some(1));

    map.reset();
    assert_eq!(state_hash(&map, 0) as i64, f["final_reset_state_fnv"].as_i64().unwrap());
}
