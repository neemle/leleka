//! The int8 value-only and K8V4 append and gather kernels against the reference.

#[allow(unused_imports)]
use super::*;

/// The twelve cells every section appends, the page table and the cells it gathers.
struct Cells {
    ks: Vec<Vec<f32>>,
    vs: Vec<Vec<f32>>,
    rows: u64,
    table: [i32; 3],
    ids: [i32; 6],
}

impl Cells {
    /// Pools of `format` with all cells appended (values passed through `value`), the streaming host copy when given.
    fn append_all(
        &self,
        format: KvFormat,
        (pools, mut host): (&mut PoolSet, Option<&mut PoolSet>),
        table: &[i32],
        value: impl Fn(&[f32]) -> Vec<f32>,
    ) {
        for pos in 0..12 {
            let v = value(&self.vs[pos]);
            let host = host.as_deref_mut();
            let target = PoolTarget { pools: &mut *pools, host };
            let at = CellAt { page_table: table, position: pos as i64, shapes: &S };
            cache::append_cell(format, target, at, CellKv { k: &self.ks[pos], v: &v }, C).unwrap();
        }
    }

    fn pool(&self, format: KvFormat) -> PoolSet {
        PoolSet::new(format, &S, self.rows).unwrap()
    }
}

/// INT8 K+V resident.
fn int8_resident(f: &serde_json::Value, cells: &Cells) {
    let table = &cells.table;
    let mut p = cells.pool(KvFormat::Int8);
    cells.append_all(KvFormat::Int8, (&mut p, None), table, |v| v.to_vec());
    assert_hex_eq("int8_kq", &p.k_q, &f["int8_kq"]);
    assert_hex_eq("int8_vq", &p.v_q, &f["int8_vq"]);
    assert_hex_eq("int8_ks", &p.k_scale, &f["int8_ks"]);
    assert_hex_eq("int8_vs", &p.v_scale, &f["int8_vs"]);
    assert_hex_eq(
        "int8_gather_k",
        &u16_bytes(&cache::gather_q8(&p.k_q, &p.k_scale, table, &cells.ids, &S).unwrap()),
        &f["int8_gather_k"],
    );
    assert_hex_eq(
        "int8_gather_v",
        &u16_bytes(&cache::gather_q8(&p.v_q, &p.v_scale, table, &cells.ids, &S).unwrap()),
        &f["int8_gather_v"],
    );
}

/// INT8 with the streaming host copy.
fn int8_streaming(f: &serde_json::Value, cells: &Cells) {
    let stream = [2i32, -1, 0];
    let mut sp = cells.pool(KvFormat::Int8);
    let mut sh = cells.pool(KvFormat::Int8);
    cells.append_all(KvFormat::Int8, (&mut sp, Some(&mut sh)), &stream, |v| v.to_vec());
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
}

/// V-only.
fn value_only(f: &serde_json::Value, cells: &Cells) {
    let mut vo = cells.pool(KvFormat::Int8Keyless);
    cells.append_all(KvFormat::Int8Keyless, (&mut vo, None), &cells.table, |v| v.to_vec());
    assert_hex_eq("vonly_vq", &vo.v_q, &f["vonly_vq"]);
    assert_hex_eq("vonly_vs", &vo.v_scale, &f["vonly_vs"]);
}

/// K8V4.
fn k8v4(f: &serde_json::Value, cells: &Cells) {
    let table = &cells.table;
    let mut h = cells.pool(KvFormat::K8V4);
    cells.append_all(KvFormat::K8V4, (&mut h, None), table, rotate);
    assert_hex_eq("k8v4_kq", &h.k_q, &f["k8v4_kq"]);
    assert_hex_eq("k8v4_ks", &h.k_scale, &f["k8v4_ks"]);
    assert_hex_eq("k8v4_v4", &h.v_q4, &f["k8v4_v4"]);
    assert_hex_eq(
        "k8v4_gather_k",
        &u16_bytes(&cache::gather_q8(&h.k_q, &h.k_scale, table, &cells.ids, &S).unwrap()),
        &f["k8v4_gather_k"],
    );
    assert_hex_eq(
        "k8v4_gather_v",
        &u16_bytes(&cache::gather_q4(&h.v_q4, table, &cells.ids, &S).unwrap()),
        &f["k8v4_gather_v"],
    );
}

#[test]
fn int8_valueonly_and_k8v4_append_and_gather_match_the_reference() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["q8"];
    let (ks, vs) = cells(41, 12, 2.0);
    assert_eq!(input_fnv(&ks.concat(), &vs.concat()) as i64, f["input_fnv"].as_i64().unwrap());
    let all = Cells { ks, vs, rows: 3 * S.rows_per_page(), table: [1, 2, 0], ids: [0, 1, 3, 8, 10, 11] };
    int8_resident(f, &all);
    int8_streaming(f, &all);
    value_only(f, &all);
    k8v4(f, &all);
}
