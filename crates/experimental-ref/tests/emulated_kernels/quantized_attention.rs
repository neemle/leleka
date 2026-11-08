//! The quantized attention kernels against the double-precision reference.

#[allow(unused_imports)]
use super::*;

/// The inputs shared by the three modes: the page table, the cells' keys and values, the queries and the cell
/// selections of the two queries.
struct AttnCase {
    table: Vec<i32>,
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    q: Vec<f32>,
    selections: Vec<Vec<i32>>,
}

impl AttnCase {
    fn new(f: &serde_json::Value) -> Self {
        let mut g = Lcg::new(81);
        let (mut kc, mut vc) = (Vec::new(), Vec::new());
        for _ in 0..CELLS {
            kc.push((0..512).map(|_| g.soft() * 1.5).collect::<Vec<f32>>());
            vc.push((0..512).map(|_| g.soft() * 1.5).collect::<Vec<f32>>());
        }
        let q: Vec<f32> = (0..NQ * NH * 256).map(|_| g.soft()).collect();
        let fnv = fnv1a(&f32_bytes(&q))
            ^ fnv1a(&f32_bytes(&kc[0])).wrapping_mul(3)
            ^ fnv1a(&f32_bytes(&vc[CELLS - 1])).wrapping_mul(5);
        assert_eq!(fnv as i64, f["input_fnv"].as_i64().unwrap());
        let sel_full: Vec<i32> = (0..CELLS as i32).collect();
        let sel_short: Vec<i32> = (0..66).collect();
        Self { table: (0..18).map(|i| (i * 5 + 3) % 18).collect(), kc, vc, q, selections: vec![sel_full, sel_short] }
    }

    /// Pools of `format` holding every cell, appended as `keys_values(cell)` gives them.
    fn pools(&self, format: KvFormat, keys_values: impl Fn(usize) -> (Vec<f32>, Vec<f32>)) -> PoolSet {
        let mut pools = PoolSet::new(format, &S, 18 * S.rows_per_page()).unwrap();
        for c in 0..CELLS {
            let (k, v) = keys_values(c);
            let target = PoolTarget { pools: &mut pools, host: None };
            let at = CellAt { page_table: &self.table, position: c as i64, shapes: &S };
            cache::append_cell(format, target, at, CellKv { k: &k, v: &v }, C).unwrap();
        }
        pools
    }
}

/// One query's slice of a batch of queries.
fn per_q(x: &[f32]) -> Vec<Vec<f32>> {
    (0..NQ).map(|b| x[b * NH * 256..(b + 1) * NH * 256].to_vec()).collect()
}

/// Mode 2: Q4_0 K and V rotated, rotated query.
fn mode2(f: &serde_json::Value, case: &AttnCase) {
    let pools = case.pools(KvFormat::Q4_0, |c| (rotate(&case.kc[c]), rotate(&case.vc[c])));
    let table = &case.table;
    let qr = per_q(&rotate(&case.q));
    let got = hex_f32(f["m2"]["out"].as_str().unwrap());
    check_attention(
        "mode 2",
        &got,
        &qr,
        &case.selections,
        KvDequantizers {
            k: &|ids| cache::dequant_q4(&pools.k_q4, table, ids, &S).unwrap(),
            v: &|ids| cache::dequant_q4(&pools.v_q4, table, ids, &S).unwrap(),
        },
    );
}

/// Mode 3: INT8 K (unrotated), Q4_0 V (rotated).
fn mode3(f: &serde_json::Value, case: &AttnCase) {
    let pools = case.pools(KvFormat::K8V4, |c| (case.kc[c].clone(), rotate(&case.vc[c])));
    let table = &case.table;
    let got = hex_f32(f["m3"]["out"].as_str().unwrap());
    check_attention(
        "mode 3",
        &got,
        &per_q(&case.q),
        &case.selections,
        KvDequantizers {
            k: &|ids| cache::dequant_q8(&pools.k_q, &pools.k_scale, table, ids, &S).unwrap(),
            v: &|ids| cache::dequant_q4(&pools.v_q4, table, ids, &S).unwrap(),
        },
    );
}

/// The queries of mode 4: routed, then rotated by the position tables (`mpos` per sector when `vision`).
fn route_and_encode(q: &[f32], tables: (&[f32], &[f32]), (mpos, qpos): (&[i32], [i32; 2]), vision: bool) -> Vec<f32> {
    let (cos, sin) = tables;
    let matrices = routing_matrices(NH);
    let mut routed = q.to_vec();
    keyless::route_query(&mut routed, &matrices, NQ, NH).unwrap();
    for b in 0..NQ {
        for h in 0..NH {
            for d in 0..32 {
                let i = (b * NH + h) * 256 + d;
                let rp = if vision { mpos[qpos[b] as usize * 3 + d % 3] } else { qpos[b] } as usize;
                let (a, v2, c, s) = (routed[i], routed[i + 32], cos[rp * 32 + d], sin[rp * 32 + d]);
                routed[i] = a * c - v2 * s;
                routed[i + 32] = a * s + v2 * c;
            }
        }
    }
    routed
}

/// Mode 4: V-only, routed + position-encoded queries, keys rebuilt from V.
fn mode4(f: &serde_json::Value, case: &AttnCase) {
    let pools = case.pools(KvFormat::Int8Keyless, |c| (case.kc[c].clone(), case.vc[c].clone()));
    let table = &case.table;
    let cos = hex_f32(f["cos"].as_str().unwrap());
    let sin = hex_f32(f["sin"].as_str().unwrap());
    let mpos: Vec<i32> = (0..CELLS).flat_map(|cell| (0..3).map(move |sector| (cell / (sector + 2)) as i32)).collect();
    let qpos = [CELLS as i32 - 1, 51];
    let kids: Vec<Vec<i32>> = qpos.iter().map(|p| (0..=*p).filter(|c| c % 3 != 1).collect()).collect();
    for (vision, key) in [(false, "m4"), (true, "m4_mrope")] {
        let routed = route_and_encode(&case.q, (&cos, &sin), (&mpos, qpos), vision);
        let got = hex_f32(f[key]["out"].as_str().unwrap());
        let mrope = if vision { Some(&mpos[..]) } else { None };
        let value = |ids: &[i32]| cache::dequant_q8(&pools.v_q, &pools.v_scale, table, ids, &S).unwrap();
        let keys = |ids: &[i32]| -> Vec<f32> {
            let v = value(ids);
            let mut out = Vec::with_capacity(v.len());
            for (i, &cell) in ids.iter().enumerate() {
                for kvh in 0..2 {
                    out.extend(keyless::key_from_value(&v[(i * 2 + kvh) * 256..][..256], cell, &cos, &sin, mrope));
                }
            }
            out
        };
        check_attention(key, &got, &per_q(&routed), &kids, KvDequantizers { k: &keys, v: &value });
    }
}

#[test]
fn quantized_attention_kernels_match_the_double_precision_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["attn"];
    let case = AttnCase::new(f);
    mode2(f, &case);
    mode3(f, &case);
    mode4(f, &case);
}
