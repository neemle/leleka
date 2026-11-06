//! The int8 value-only and K8V4 append and gather kernels against the reference.

#[allow(unused_imports)]
use super::*;

#[test]
fn int8_valueonly_and_k8v4_append_and_gather_match_the_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["q8"];
    let rows = 3 * S.rows_per_page();
    let (ks, vs) = cells(41, 12, 2.0);
    assert_eq!(
        input_fnv(&ks.concat(), &vs.concat()) as i64,
        f["input_fnv"].as_i64().unwrap()
    );
    let table = [1i32, 2, 0];
    let stream = [2i32, -1, 0];
    let ids = [0i32, 1, 3, 8, 10, 11];

    // 1. INT8 K+V resident
    let mut p = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(
            KvFormat::Int8,
            &mut p,
            None,
            &table,
            pos as i64,
            &ks[pos],
            &vs[pos],
            &S,
            C,
        )
        .unwrap();
    }
    assert_hex_eq("int8_kq", &p.k_q, &f["int8_kq"]);
    assert_hex_eq("int8_vq", &p.v_q, &f["int8_vq"]);
    assert_hex_eq("int8_ks", &p.k_scale, &f["int8_ks"]);
    assert_hex_eq("int8_vs", &p.v_scale, &f["int8_vs"]);
    assert_hex_eq(
        "int8_gather_k",
        &u16_bytes(&cache::gather_q8(&p.k_q, &p.k_scale, &table, &ids, &S).unwrap()),
        &f["int8_gather_k"],
    );
    assert_hex_eq(
        "int8_gather_v",
        &u16_bytes(&cache::gather_q8(&p.v_q, &p.v_scale, &table, &ids, &S).unwrap()),
        &f["int8_gather_v"],
    );

    // 2. INT8 with the streaming host copy
    let mut sp = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    let mut sh = PoolSet::new(KvFormat::Int8, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(
            KvFormat::Int8,
            &mut sp,
            Some(&mut sh),
            &stream,
            pos as i64,
            &ks[pos],
            &vs[pos],
            &S,
            C,
        )
        .unwrap();
    }
    for (name, got) in [
        ("stream_kq", &sp.k_q),
        ("stream_vq", &sp.v_q),
        ("stream_ks", &sp.k_scale),
        ("stream_vs", &sp.v_scale),
        ("stream_host_kq", &sh.k_q),
        ("stream_host_vq", &sh.v_q),
        ("stream_host_ks", &sh.k_scale),
        ("stream_host_vs", &sh.v_scale),
    ] {
        assert_hex_eq(name, got, &f[name]);
    }

    // 3. V-only
    let mut vo = PoolSet::new(KvFormat::Int8Keyless, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(
            KvFormat::Int8Keyless,
            &mut vo,
            None,
            &table,
            pos as i64,
            &ks[pos],
            &vs[pos],
            &S,
            C,
        )
        .unwrap();
    }
    assert_hex_eq("vonly_vq", &vo.v_q, &f["vonly_vq"]);
    assert_hex_eq("vonly_vs", &vo.v_scale, &f["vonly_vs"]);

    // 4. K8V4
    let mut h = PoolSet::new(KvFormat::K8V4, &S, rows).unwrap();
    for pos in 0..12 {
        cache::append_cell(
            KvFormat::K8V4,
            &mut h,
            None,
            &table,
            pos as i64,
            &ks[pos],
            &rotate(&vs[pos]),
            &S,
            C,
        )
        .unwrap();
    }
    assert_hex_eq("k8v4_kq", &h.k_q, &f["k8v4_kq"]);
    assert_hex_eq("k8v4_ks", &h.k_scale, &f["k8v4_ks"]);
    assert_hex_eq("k8v4_v4", &h.v_q4, &f["k8v4_v4"]);
    assert_hex_eq(
        "k8v4_gather_k",
        &u16_bytes(&cache::gather_q8(&h.k_q, &h.k_scale, &table, &ids, &S).unwrap()),
        &f["k8v4_gather_k"],
    );
    assert_hex_eq(
        "k8v4_gather_v",
        &u16_bytes(&cache::gather_q4(&h.v_q4, &table, &ids, &S).unwrap()),
        &f["k8v4_gather_v"],
    );
}
