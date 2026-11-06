//! The quantized attention kernels against the double-precision reference.

#[allow(unused_imports)]
use super::*;

#[test]
fn quantized_attention_kernels_match_the_double_precision_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["attn"];
    let table: Vec<i32> = (0..18).map(|i| (i * 5 + 3) % 18).collect();
    let rows = 18 * S.rows_per_page();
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
    let selections = vec![sel_full, sel_short];
    let per_q =
        |x: &[f32]| -> Vec<Vec<f32>> { (0..NQ).map(|b| x[b * NH * 256..(b + 1) * NH * 256].to_vec()).collect() };

    // ---- mode 2: Q4_0 K and V rotated, rotated query
    {
        let mut pools = PoolSet::new(KvFormat::Q4_0, &S, rows).unwrap();
        for c in 0..CELLS {
            cache::append_cell(
                KvFormat::Q4_0,
                &mut pools,
                None,
                &table,
                c as i64,
                &rotate(&kc[c]),
                &rotate(&vc[c]),
                &S,
                C,
            )
            .unwrap();
        }
        let qr = per_q(&rotate(&q));
        let got = hex_f32(f["m2"]["out"].as_str().unwrap());
        check_attention(
            "mode 2",
            &got,
            &qr,
            &selections,
            &|ids| cache::dequant_q4(&pools.k_q4, &table, ids, &S).unwrap(),
            &|ids| cache::dequant_q4(&pools.v_q4, &table, ids, &S).unwrap(),
        );
    }
    // ---- mode 3: INT8 K (unrotated), Q4_0 V (rotated)
    {
        let mut pools = PoolSet::new(KvFormat::K8V4, &S, rows).unwrap();
        for c in 0..CELLS {
            cache::append_cell(
                KvFormat::K8V4,
                &mut pools,
                None,
                &table,
                c as i64,
                &kc[c],
                &rotate(&vc[c]),
                &S,
                C,
            )
            .unwrap();
        }
        let got = hex_f32(f["m3"]["out"].as_str().unwrap());
        check_attention(
            "mode 3",
            &got,
            &per_q(&q),
            &selections,
            &|ids| cache::dequant_q8(&pools.k_q, &pools.k_scale, &table, ids, &S).unwrap(),
            &|ids| cache::dequant_q4(&pools.v_q4, &table, ids, &S).unwrap(),
        );
    }
    // ---- mode 4: V-only, routed + position-encoded queries, keys rebuilt from V
    {
        let mut pools = PoolSet::new(KvFormat::Int8Keyless, &S, rows).unwrap();
        for c in 0..CELLS {
            cache::append_cell(
                KvFormat::Int8Keyless,
                &mut pools,
                None,
                &table,
                c as i64,
                &kc[c],
                &vc[c],
                &S,
                C,
            )
            .unwrap();
        }
        let cos = hex_f32(f["cos"].as_str().unwrap());
        let sin = hex_f32(f["sin"].as_str().unwrap());
        let mpos: Vec<i32> = (0..CELLS)
            .flat_map(|cell| (0..3).map(move |sector| (cell / (sector + 2)) as i32))
            .collect();
        let qpos = [CELLS as i32 - 1, 51];
        let matrices = routing_matrices(NH);
        let kids: Vec<Vec<i32>> = qpos.iter().map(|p| (0..=*p).filter(|c| c % 3 != 1).collect()).collect();
        for (vision, key) in [(false, "m4"), (true, "m4_mrope")] {
            let mut routed = q.clone();
            keyless::route_query(&mut routed, &matrices, NQ, NH).unwrap();
            for b in 0..NQ {
                for h in 0..NH {
                    for d in 0..32 {
                        let i = (b * NH + h) * 256 + d;
                        let rp = if vision {
                            mpos[qpos[b] as usize * 3 + d % 3]
                        } else {
                            qpos[b]
                        } as usize;
                        let (a, v2, c, s) = (routed[i], routed[i + 32], cos[rp * 32 + d], sin[rp * 32 + d]);
                        routed[i] = a * c - v2 * s;
                        routed[i + 32] = a * s + v2 * c;
                    }
                }
            }
            let got = hex_f32(f[key]["out"].as_str().unwrap());
            let mrope = if vision { Some(&mpos[..]) } else { None };
            let value = |ids: &[i32]| cache::dequant_q8(&pools.v_q, &pools.v_scale, &table, ids, &S).unwrap();
            let keys = |ids: &[i32]| -> Vec<f32> {
                let v = value(ids);
                let mut out = Vec::with_capacity(v.len());
                for (i, &cell) in ids.iter().enumerate() {
                    for kvh in 0..2 {
                        out.extend(keyless::key_from_value(
                            &v[(i * 2 + kvh) * 256..][..256],
                            cell,
                            &cos,
                            &sin,
                            mrope,
                        ));
                    }
                }
                out
            };
            check_attention(key, &got, &per_q(&routed), &kids, &keys, &value);
        }
    }
}
