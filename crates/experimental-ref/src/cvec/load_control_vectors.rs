//! Moved out of the parent module by STRA-338: fn load_control_vectors, fn check_tables, fn sigmoid, fn warp_xor_sum, fn apply.

#[allow(unused_imports)]
use super::*;


/// `load_control_vectors`: every file's `direction.<l>` times its scale, summed (f32 multiply then add), then the
/// project/add tables. `files` are `(label, bytes, scale)`. A `direction.<l>` with `l < 1` or `l >= n_layers` is
/// ignored (layer 0 has no vector; past the model is ignored, as in llama.cpp).
pub fn load_control_vectors(
    files: &[(String, Vec<u8>, f32)],
    n_layers: i64,
    n_embd: i64,
    hc: i64,
    o: &CvecOptions,
) -> Result<CvecTables, CvecError> {
    let (l_n, n) = (n_layers as usize, n_embd as usize);
    let mut data = vec![0.0f32; l_n * n];
    let mut have = vec![false; l_n];
    for (label, bytes, scale) in files {
        let f = parse_gguf(bytes)?;
        if f.architecture.as_deref() != Some("controlvector") {
            return Err(CvecError::NotAControlVector(label.clone()));
        }
        let mut found = 0;
        for t in &f.tensors {
            let Some(rest) = t.name.strip_prefix("direction.") else { continue };
            // std::strtol: an optional sign and leading digits, anything else stops the parse (0 if none)
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let l: i64 = digits.parse().unwrap_or(0);
            if l < 1 || l >= n_layers {
                continue;
            }
            if t.ggml_type != 0 || t.elements() != n as u64 {
                return Err(CvecError::BadTensor { file: label.clone(), tensor: t.name.clone(), n_embd });
            }
            let src = &bytes[t.data.clone()];
            for j in 0..n {
                let v = f32::from_le_bytes(src[j * 4..j * 4 + 4].try_into().expect("4"));
                data[l as usize * n + j] += *scale * v;
            }
            have[l as usize] = true;
            found += 1;
        }
        if found == 0 {
            return Err(CvecError::NoDirections(label.clone()));
        }
    }
    let first = if o.first <= 0 { 1 } else { o.first };
    let last = if o.last <= 0 || o.last >= n_layers { n_layers - 1 } else { o.last };
    let single = if o.mode == CvecMode::Project { o.single } else { -1 };
    if single >= 0 && (single >= n_layers || !have[single as usize]) {
        return Err(CvecError::NoSingleDirection(single));
    }
    let mut dir = vec![0.0f32; l_n * n];
    let mut s = vec![0.0f32; l_n];
    let mut steered = 0;
    for l in first..=last {
        let src = if single >= 0 { single } else { l };
        if src < 0 || src >= n_layers || !have[src as usize] {
            continue;
        }
        let d = &data[src as usize * n..(src as usize + 1) * n];
        match o.mode {
            CvecMode::Project => {
                let mut nrm = 0.0f64;
                for v in d {
                    nrm += f64::from(*v) * f64::from(*v);
                }
                let nrm = nrm.sqrt();
                if nrm <= 0.0 {
                    continue;
                }
                s[l as usize] = nrm as f32;
                for j in 0..n {
                    dir[l as usize * n + j] = (f64::from(d[j]) / nrm) as f32;
                }
            }
            CvecMode::Add => {
                s[l as usize] = 1.0;
                dir[l as usize * n..(l as usize + 1) * n].copy_from_slice(d);
            }
        }
        steered += 1;
    }
    if steered == 0 {
        return Err(CvecError::NothingSteered { first, last });
    }
    check_tables(&dir, &s, n_embd)?;
    let summary = format!(
        "{}:{}-{}{}",
        if o.mode == CvecMode::Project { "project" } else { "add" },
        first,
        last,
        if single >= 0 { format!(":single{single}") } else { String::new() }
    );
    let steered_flags = s.iter().map(|v| *v != 0.0).collect();
    Ok(CvecTables { dir, s, mode: o.mode, first, last, n_embd, hc, steered: steered_flags, summary })
}

/// The admission of `cvec_upload`.
pub fn check_tables(dir: &[f32], s: &[f32], n_embd: i64) -> Result<(), CvecError> {
    if n_embd < 1 || n_embd > (THREADS * MAXK) as i64 {
        return Err(CvecError::UnsupportedEmbd);
    }
    if s.is_empty() || dir.len() != s.len() * n_embd as usize {
        return Err(CvecError::BadTables);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------- kernel

/// The fused hyper-connection read's gate (`sigmoidf_`, `1 / (1 + __expf(-x))`). The device uses the fast
/// intrinsic; this is the libm result, so a pending write is exact only up to that intrinsic's error.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Butterfly sum over 32 lanes with `__shfl_xor_sync` offsets 16, 8, 4, 2, 1 (every lane ends with the same
/// value; lane 0's is returned).
pub fn warp_xor_sum(mut lanes: [f32; 32]) -> f32 {
    let mut o = 16;
    while o > 0 {
        let prev = lanes;
        for l in 0..32 {
            lanes[l] = prev[l] + prev[l ^ o];
        }
        o >>= 1;
    }
    lanes[0]
}

/// One `cvec_apply` over a batch: `R` is `T` rows of `r_ld` floats, each holding `hc` streams of `n`. With
/// `write`, the pending FFN write `R += bo * 2 sigmoid(inj / hc)` is applied first (`bo` rows of `bo_ld`,
/// `inj` rows of `inj_ld`). Literal twin of `cvec_kernel`'s per-thread dataflow, including the reduction tree.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)] // thread/k indices mirror the CUDA text
pub fn apply(
    r: &mut [f32],
    tables: &CvecTables,
    on: bool,
    layer: usize,
    t_count: usize,
    r_ld: usize,
    pending: Option<(&[f32], usize, &[f32], usize)>,
) {
    let (n, hc) = (tables.n_embd as usize, tables.hc as usize);
    let write = pending.is_some();
    let s = tables.s[layer];
    let steer = on && s != 0.0;
    if !steer && !write {
        return;
    }
    let v = &tables.dir[layer * n..(layer + 1) * n];
    for t in 0..t_count {
        for c in 0..hc {
            let base = t * r_ld + c * n;
            let (w, b) = match pending {
                Some((bo, bo_ld, inj, inj_ld)) => (2.0 * sigmoid(inj[t * inj_ld + c] / hc as f32), Some(&bo[t * bo_ld..][..n])),
                None => (0.0, None),
            };
            // per-thread registers
            let mut x = vec![[0.0f32; MAXK]; THREADS];
            let mut dots = [0.0f32; THREADS];
            for tid in 0..THREADS {
                let mut dot = 0.0f32;
                for k in 0..MAXK {
                    let d = tid + k * THREADS;
                    if d < n {
                        let mut xv = r[base + d];
                        if let Some(b) = b {
                            xv = b[d].mul_add(w, xv);
                        }
                        x[tid][k] = xv;
                        if steer && tables.mode == CvecMode::Project {
                            dot = xv.mul_add(v[d], dot);
                        }
                    }
                }
                dots[tid] = dot;
            }
            let mut dot = 0.0f32;
            if steer && tables.mode == CvecMode::Project {
                let mut part = [0.0f32; THREADS / 32];
                for (w_i, p) in part.iter_mut().enumerate() {
                    let mut lanes = [0.0f32; 32];
                    lanes.copy_from_slice(&dots[w_i * 32..w_i * 32 + 32]);
                    *p = warp_xor_sum(lanes);
                }
                let mut lanes = [0.0f32; 32];
                lanes[..THREADS / 32].copy_from_slice(&part);
                dot = warp_xor_sum(lanes) * s; // s (h . v)
            }
            for tid in 0..THREADS {
                for k in 0..MAXK {
                    let d = tid + k * THREADS;
                    if d < n {
                        let mut xv = x[tid][k];
                        if steer {
                            xv = if tables.mode == CvecMode::Project { (-dot).mul_add(v[d], xv) } else { xv + v[d] };
                        }
                        r[base + d] = xv;
                    }
                }
            }
        }
    }
}
