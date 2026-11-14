//! Tests of control vectors: GGUF parsing (layer 0 and layers past the model ignored), project and add modes, single-
//! layer sources, rejections, steering of the residual streams, the pending FFN write and the warp reduction tree.

use super::*;

// ---- a tiny GGUF writer for the tests (v3, F32 tensors)
fn put_str(b: &mut Vec<u8>, t: &str) {
    b.extend_from_slice(&(t.len() as u64).to_le_bytes());
    b.extend_from_slice(t.as_bytes());
}

fn pad32(b: &mut Vec<u8>) {
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
}

fn gguf_header(b: &mut Vec<u8>, arch: &str, hint: Option<&str>, n_tensors: usize) {
    b.extend_from_slice(&0x4655_4747u32.to_le_bytes());
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(n_tensors as u64).to_le_bytes());
    b.extend_from_slice(&(1 + u64::from(hint.is_some())).to_le_bytes());
    put_str(b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    put_str(b, arch);
    if let Some(h) = hint {
        put_str(b, "controlvector.model_hint");
        b.extend_from_slice(&8u32.to_le_bytes());
        put_str(b, h);
    }
}

fn gguf(arch: &str, hint: Option<&str>, tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
    let mut b = Vec::new();
    gguf_header(&mut b, arch, hint, tensors.len());
    let mut off = 0u64;
    for (name, v) in tensors {
        put_str(&mut b, name);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&off.to_le_bytes());
        off += (v.len() * 4).div_ceil(32) as u64 * 32;
    }
    pad32(&mut b);
    for (_, v) in tensors {
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        pad32(&mut b);
    }
    b
}

fn vec_of(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect()
}

#[test]
fn parses_and_ignores_layer_zero_and_past_the_model() {
    let n = 8;
    let tensors = [
        ("direction.0", vec_of(n, 0.0)),
        ("direction.2", vec_of(n, 2.0)),
        ("direction.9", vec_of(n, 9.0)),
    ];
    let bytes = gguf("controlvector", Some("qwen4exp"), &tensors);
    let f = parse_gguf(&bytes).unwrap();
    assert_eq!(f.architecture.as_deref(), Some("controlvector"));
    assert_eq!(f.model_hint.as_deref(), Some("qwen4exp"));
    assert_eq!(f.tensors.len(), 3);
    let files = [("a.gguf".into(), bytes, 1.5)];
    let t = load_control_vectors(&files, 4, n as i64, 2, &CvecOptions::default()).unwrap();
    assert_eq!(t.summary, "add:1-3");
    assert!(t.covers(2) && !t.covers(1) && !t.covers(3) && !t.covers(0));
    let want = 1.5 * vec_of(n, 2.0)[3];
    assert_eq!(t.dir[2 * n + 3], want + 0.0);
}

#[test]
fn project_mode_normalizes_and_scale_is_the_norm() {
    let n = 16;
    let d = vec_of(n, 1.0);
    let bytes = gguf("controlvector", None, &[("direction.1", d.clone())]);
    let o = CvecOptions { mode: CvecMode::Project, first: 1, last: 3, single: -1 };
    let t = load_control_vectors(&[("a".into(), bytes, 2.0)], 4, n as i64, 4, &o).unwrap();
    let nrm: f64 = d.iter().map(|v| f64::from(2.0 * v).powi(2)).sum::<f64>().sqrt();
    assert!((f64::from(t.s[1]) - nrm).abs() < 1e-5);
    let unit: f64 = (0..n).map(|j| f64::from(t.dir[n + j]).powi(2)).sum();
    assert!((unit - 1.0).abs() < 1e-6);
    assert_eq!(t.s[2], 0.0); // layer 2 has no direction
    assert_eq!(t.summary, "project:1-3");
}

#[test]
fn single_layer_direction_steers_every_layer() {
    let n = 8;
    let bytes = gguf("controlvector", None, &[("direction.2", vec_of(n, 2.0))]);
    let o = CvecOptions { mode: CvecMode::Project, first: 1, last: 3, single: 2 };
    let t = load_control_vectors(&[("a".into(), bytes.clone(), 1.0)], 4, n as i64, 2, &o).unwrap();
    assert!(t.covers(1) && t.covers(2) && t.covers(3));
    assert_eq!(t.summary, "project:1-3:single2");
    let o = CvecOptions { single: 3, ..o };
    assert_eq!(
        load_control_vectors(&[("a".into(), bytes, 1.0)], 4, n as i64, 2, &o),
        Err(CvecError::NoSingleDirection(3))
    );
}

#[test]
fn rejections() {
    let n = 8;
    let ok = gguf("controlvector", None, &[("direction.1", vec_of(n, 1.0))]);
    let load = |bytes: Vec<u8>, o: CvecOptions| {
        load_control_vectors(&[("f".into(), bytes, 1.0)], 4, n as i64, 2, &o)
    };
    let d = CvecOptions::default();
    let llama = gguf("llama", None, &[("direction.1", vec_of(n, 1.0))]);
    assert!(matches!(load(llama, d), Err(CvecError::NotAControlVector(_))));
    let wide = gguf("controlvector", None, &[("direction.1", vec_of(n + 1, 1.0))]);
    assert!(matches!(load(wide, d), Err(CvecError::BadTensor { .. })));
    let foo = gguf("controlvector", None, &[("foo", vec_of(n, 1.0))]);
    assert!(matches!(load(foo, d), Err(CvecError::NoDirections(_))));
    assert!(matches!(load(ok[..20].to_vec(), d), Err(CvecError::Gguf(_))));
    let mut bad_magic = ok.clone();
    bad_magic[0] = 0;
    assert!(matches!(load(bad_magic, d), Err(CvecError::Gguf(_))));
    // steered layers outside the requested range
    let o = CvecOptions { first: 2, last: 3, ..d };
    assert_eq!(load(ok, o), Err(CvecError::NothingSteered { first: 2, last: 3 }));
    // a zero direction in project mode is skipped
    let zero = gguf("controlvector", None, &[("direction.1", vec![0.0; n])]);
    assert!(matches!(load(zero, CvecOptions { mode: CvecMode::Project, ..d }), Err(CvecError::NothingSteered { .. })));
    assert_eq!(check_tables(&[0.0; 10], &[0.0; 2], 5), Ok(()));
    assert_eq!(check_tables(&[0.0; 10], &[0.0; 2], 6), Err(CvecError::BadTables));
    assert_eq!(check_tables(&[], &[], 5), Err(CvecError::BadTables));
    assert_eq!(check_tables(&[0.0; 4097 * 2], &[0.0; 2], 4097), Err(CvecError::UnsupportedEmbd));
}

/// The size of a test table: `l` layers of `n` values, `hc` streams, the steered layer `layer`.
#[derive(Clone, Copy)]
struct TableShape {
    embedding_width: usize,
    stream_count: usize,
    steered_layer: usize,
    layer_count: usize,
}

fn tables(mode: CvecMode, shape: TableShape, scale: f32) -> CvecTables {
    let TableShape { embedding_width: n, stream_count: hc, steered_layer: layer, layer_count: l } = shape;
    let mut dir = vec![0.0f32; l * n];
    let mut s = vec![0.0f32; l];
    let v = vec_of(n, 3.0);
    let nrm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    match mode {
        CvecMode::Project => {
            for j in 0..n {
                dir[layer * n + j] = (f64::from(v[j]) / nrm) as f32;
            }
            s[layer] = scale; // s = 1 projects the direction out, s = 2 reflects the component
        }
        CvecMode::Add => {
            dir[layer * n..(layer + 1) * n].copy_from_slice(&v);
            s[layer] = 1.0;
        }
    }
    let steered = s.iter().map(|x| *x != 0.0).collect();
    let (last, n_embd, hc) = (l as i64 - 1, n as i64, hc as i64);
    CvecTables { dir, s, mode, first: 1, last, n_embd, hc, steered, summary: String::new() }
}

#[test]
fn project_removes_the_component_and_add_adds() {
    let (n, hc, t_count) = (600usize, 3usize, 2usize);
    let r_ld = hc * n;
    let r0: Vec<f32> = (0..t_count * r_ld).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.3).collect();
    let shape = TableShape { embedding_width: n, stream_count: hc, steered_layer: 2, layer_count: 4 };
    let tp = tables(CvecMode::Project, shape, 1.0);
    assert_projection_removes_the_component(&tp, &r0, (n, hc, t_count));
    // off: unchanged
    let mut r = r0.clone();
    apply(CvecRows { residual: &mut r, row_count: t_count, row_stride: r_ld }, &tp, false, 2, None);
    assert_eq!(r, r0);
    // a layer without a direction is untouched
    apply(CvecRows { residual: &mut r, row_count: t_count, row_stride: r_ld }, &tp, true, 1, None);
    assert_eq!(r, r0);
    // add
    let ta = tables(CvecMode::Add, shape, 1.0);
    assert_add_adds_the_direction(&ta, &r0, (n, hc, t_count));
}

fn assert_projection_removes_the_component(tp: &CvecTables, r0: &[f32], (n, hc, t_count): (usize, usize, usize)) {
    let r_ld = hc * n;
    let mut r = r0.to_vec();
    apply(CvecRows { residual: &mut r, row_count: t_count, row_stride: r_ld }, tp, true, 2, None);
    for t in 0..t_count {
        for c in 0..hc {
            let after: f64 = (0..n)
                .map(|j| f64::from(r[t * r_ld + c * n + j]) * f64::from(tp.dir[2 * n + j]))
                .sum();
            assert!(after.abs() < 1e-3, "{after}");
        }
    }
}

fn assert_add_adds_the_direction(ta: &CvecTables, r0: &[f32], (n, hc, t_count): (usize, usize, usize)) {
    let r_ld = hc * n;
    let mut r = r0.to_vec();
    apply(CvecRows { residual: &mut r, row_count: t_count, row_stride: r_ld }, ta, true, 2, None);
    for t in 0..t_count {
        for c in 0..hc {
            for j in 0..n {
                assert_eq!(r[t * r_ld + c * n + j], r0[t * r_ld + c * n + j] + ta.dir[2 * n + j]);
            }
        }
    }
}

#[test]
fn pending_write_is_applied_even_when_the_vector_is_off() {
    let (n, hc) = (300usize, 2usize);
    let r0: Vec<f32> = (0..hc * n).map(|i| (i % 11) as f32 * 0.1).collect();
    let bo: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
    let inj = vec![0.5f32, -1.0];
    let shape = TableShape { embedding_width: n, stream_count: hc, steered_layer: 2, layer_count: 4 };
    let tp = tables(CvecMode::Project, shape, 1.0);
    let mut r = r0.clone();
    apply(CvecRows { residual: &mut r, row_count: 1, row_stride: hc * n }, &tp, false, 2, Some((&bo, n, &inj, hc)));
    for c in 0..hc {
        let w = 2.0 * sigmoid(inj[c] / hc as f32);
        for j in 0..n {
            assert_eq!(r[c * n + j], bo[j].mul_add(w, r0[c * n + j]));
        }
    }
}

#[test]
fn warp_sum_is_a_butterfly_tree() {
    let mut lanes = [0.0f32; 32];
    for (i, l) in lanes.iter_mut().enumerate() {
        *l = (i + 1) as f32;
    }
    assert_eq!(warp_xor_sum(lanes), 528.0);
    // lanes >= 8 zero: the final reduction of 8 warp partials
    let mut p = [0.0f32; 32];
    for (i, l) in p.iter_mut().take(8).enumerate() {
        *l = 1.0 / (i as f32 + 3.0);
    }
    let want = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
    assert_eq!(warp_xor_sum(p), want);
}
