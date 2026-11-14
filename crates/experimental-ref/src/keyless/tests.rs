//! Tests of keyless V-only QSA: query routing, output-major routing matrix, position handling, key reconstruction
//! of the first 64 dims, the routing artifact round trip with each admission failure, and block geometry.

use super::*;

fn identity_scaled(heads: usize, scale: f32) -> Vec<f32> {
    let mut m = vec![0.0f32; heads * DIM * DIM];
    for h in 0..heads {
        for d in 0..DIM {
            m[(h * DIM + d) * DIM + d] = scale;
        }
    }
    m
}

#[test]
fn routing_by_identity_scales_the_query_and_heads_wrap_by_block() {
    let (tokens, heads) = (2, 3);
    let mut m = identity_scaled(heads, 1.0);
    for d in 0..DIM {
        m[(2 * DIM + d) * DIM + d] = 2.0; // head 2 doubles
    }
    let mut q: Vec<f32> = (0..tokens * heads * DIM).map(|i| (i % 7) as f32 - 3.0).collect();
    let orig = q.clone();
    route_query(&mut q, &m, tokens, heads).unwrap();
    for block in 0..tokens * heads {
        let k = if block % heads == 2 { 2.0 } else { 1.0 };
        for d in 0..DIM {
            assert_eq!(q[block * DIM + d], k * orig[block * DIM + d]);
        }
    }
}

#[test]
fn routing_matrix_is_output_major() {
    // matrix row 0 sums the first two inputs: out[0] = q0 + q1
    let mut m = vec![0.0f32; DIM * DIM];
    m[0] = 1.0;
    m[1] = 1.0;
    let mut q = vec![0.0f32; DIM];
    q[0] = 3.0;
    q[1] = 4.0;
    route_query(&mut q, &m, 1, 1).unwrap();
    assert_eq!(q[0], 7.0);
    assert!(q[1..].iter().all(|v| *v == 0.0));
    assert_eq!(route_query(&mut [0.0; 10], &m, 1, 1), Err(KeylessError::Geometry));
    assert!(check_route_geometry(8, 24, 256).is_ok());
    assert!(check_route_geometry(8, 24, 128).is_err());
    assert!(check_route_geometry(i64::from(i32::MAX), 24, 256).is_err());
}

#[test]
fn mrope_is_the_cell_index_without_a_table() {
    assert_eq!(mrope_pos(None, 17, 5), 17);
    let tab = [10, 11, 12, 20, 21, 22];
    assert_eq!(mrope_pos(Some(&tab), 1, 0), 20);
    assert_eq!(mrope_pos(Some(&tab), 1, 4), 21); // pair % 3 == 1: h
    assert_eq!(mrope_pos(Some(&tab), 0, 5), 12); // pair % 3 == 2: w
}

#[test]
fn key_reconstruction_rotates_the_first_64_dims_only() {
    let v: Vec<f32> = (0..DIM).map(|i| i as f32 * 0.01).collect();
    // position 0: cos 1, sin 0 -> identity
    let (mut cos, mut sin) = (vec![0.0f32; 4 * 32], vec![0.0f32; 4 * 32]);
    for p in 0..4 {
        for d in 0..32 {
            let a = p as f32 * (d as f32 + 1.0) * 0.1;
            cos[p * 32 + d] = a.cos();
            sin[p * 32 + d] = a.sin();
        }
    }
    assert_eq!(key_from_value(&v, 0, &cos, &sin, None), v);
    let k = key_from_value(&v, 2, &cos, &sin, None);
    assert_eq!(k[64..], v[64..]);
    assert_ne!(k[..64], v[..64]);
    // rotation preserves the norm of each (d, d + 32) pair
    for d in 0..32 {
        let n0 = v[d] * v[d] + v[d + 32] * v[d + 32];
        let n1 = k[d] * k[d] + k[d + 32] * k[d + 32];
        assert!((n0 - n1).abs() < 1e-5);
    }
}

// ------------------------------------------------------------------ artifact
struct Model {
    g: KeylessGeometry,
    // (layer, role) -> (kind, elements, data)
    tensors: Vec<(u32, &'static str, i32, u64, Vec<u8>)>,
}

fn small_model() -> Model {
    let mut g = KeylessGeometry::real();
    g.qsa_layers = [3u32, 7].into_iter().collect();
    g.n_head = 2;
    g.n_head_kv = 1;
    g.n_embd = 256;
    let mut tensors = Vec::new();
    for layer in [3u32, 7] {
        for (role, mul) in [("q", 2 * 2u64), ("k", 1), ("v", 1)] {
            let elements = 256 * 256 * mul;
            // Q4_K: 256-element blocks of 144 bytes
            let nbytes = (elements / 256 * 144) as usize;
            let data: Vec<u8> = (0..nbytes).map(|i| ((i * 31 + layer as usize * 7 + role.len()) % 251) as u8).collect();
            tensors.push((layer, role, 12, elements, data));
        }
    }
    Model { g, tensors }
}

fn write_artifact(m: &Model, matrix_value: f32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    for v in [1u32, m.g.qsa_layers.len() as u32, m.g.n_head, m.g.head_dim] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // layout of scripts/prepare-keyless-routing.py: "<8s4I", then per layer "<I", 3 x "<IQQ", f32 matrices
    for layer in &m.g.qsa_layers {
        out.extend_from_slice(&layer.to_le_bytes());
        for role in ["q", "k", "v"] {
            let t = m.tensors.iter().find(|t| t.0 == *layer && t.1 == role).unwrap();
            out.extend_from_slice(&(t.2 as u32).to_le_bytes());
            out.extend_from_slice(&(t.4.len() as u64).to_le_bytes());
            out.extend_from_slice(&fnv1a64(&t.4).to_le_bytes());
        }
        for _ in 0..m.g.n_head as usize * DIM * DIM {
            out.extend_from_slice(&matrix_value.to_le_bytes());
        }
    }
    out
}

fn lookup<'m>(m: &'m Model) -> impl Fn(u32, &str) -> Option<SourceTensor<'m>> + 'm {
    move |layer, role| {
        m.tensors
            .iter()
            .find(|t| t.0 == layer && t.1 == role)
            .map(|t| SourceTensor { native_type: t.2, elements: t.3, data: &t.4 })
    }
}

fn with_byte(good: &[u8], at: usize, value: u8) -> Vec<u8> {
    let mut bad = good.to_vec();
    bad[at] = value;
    bad
}

#[test]
fn artifact_round_trip_and_each_admission_failure() {
    let m = small_model();
    let good = write_artifact(&m, 0.5);
    let routing = parse_artifact(&good, &m.g, &lookup(&m)).unwrap();
    assert_eq!(routing.layers.len(), 2);
    assert_eq!(routing.layer(7).unwrap().len(), 2 * DIM * DIM);
    assert!(routing.layer(5).is_none());

    let err = |bytes: &[u8]| parse_artifact(bytes, &m.g, &lookup(&m)).unwrap_err();
    assert_eq!(err(&with_byte(&good, 0, b'X')), KeylessError::Header);
    assert_eq!(err(&with_byte(&good, 8, 2)), KeylessError::Header); // version
    assert_eq!(err(&with_byte(&good, 12, 3)), KeylessError::Header); // layers
    assert_eq!(err(&with_byte(&good, 20, 128)), KeylessError::Header); // head_dim
    // first layer id is not a QSA layer
    assert_eq!(err(&with_byte(&good, 24, 5)), KeylessError::InvalidLayer(5));
    assert_eq!(err(&good[..good.len() - 1]), KeylessError::Truncated);
    let mut bad = good.clone();
    bad.push(0);
    assert_eq!(err(&bad), KeylessError::Trailing);
    // matrix NaN
    let mut bad = good.clone();
    let at = 24 + 4 + 3 * 20 + 16;
    bad[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(err(&bad), KeylessError::NonFinite(3));
    assert_source_mismatches(&m, &good);
    assert_duplicate_layer_refused(&m, &good);
}

fn assert_source_mismatches(m: &Model, good: &[u8]) {
    // a different source tensor: fingerprint
    let mut other = small_model();
    other.tensors[0].4[3] ^= 0xFF;
    assert_eq!(
        parse_artifact(good, &m.g, &lookup(&other)).unwrap_err(),
        KeylessError::Fingerprint { layer: 3, role: "q" }
    );
    // a different encoding
    let mut other = small_model();
    other.tensors[1].2 = 14;
    assert_eq!(
        parse_artifact(good, &m.g, &lookup(&other)).unwrap_err(),
        KeylessError::SourceMismatch { layer: 3, role: "k" }
    );
}

fn assert_duplicate_layer_refused(m: &Model, good: &[u8]) {
    let mut dup = good.to_vec();
    let layer_len = 4 + 60 + m.g.n_head as usize * DIM * DIM * 4;
    let first = dup[24..24 + 4].to_vec();
    dup[24 + layer_len..24 + layer_len + 4].copy_from_slice(&first);
    assert_eq!(
        parse_artifact(&dup, &m.g, &lookup(m)).unwrap_err(),
        KeylessError::InvalidLayer(3)
    );
}

#[test]
fn block_geometry_table() {
    assert_eq!(block_geometry(42), Some((64, 18)));
    assert_eq!(block_geometry(8), Some((32, 34)));
    assert_eq!(block_geometry(12), Some((256, 144)));
    assert_eq!(block_geometry(14), Some((256, 210)));
    assert_eq!(block_geometry(1), None);
}
