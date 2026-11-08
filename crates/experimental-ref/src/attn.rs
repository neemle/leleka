//! Decode attention over the experimental KV formats: scratch arithmetic of `qsa_decode_attn.cu` and a
//! double-precision reference of what the split-K kernel computes (softmax GQA over the selected cells).
//!
//! The device kernel accumulates in f32 in a split-K order and uses `__expf`; this reference is the exact
//! mathematical result over the *same dequantized* K/V, so agreement is a relative tolerance (the Original's own
//! parity tests use `5e-3` absolute against a host f32 reference). The attention kernels are:
//! KV_MODE 2 (Q4_0 K and V, rotated), 3 (K8V4: INT8 K, rotated Q4_0 V), 4 (keyless: V-only INT8, K rebuilt from
//! V by position). Modes 2 and 3 return the output in the *rotated* domain; the caller applies the FWHT.

use crate::layout::QsaShapes;

pub const HD: usize = 256;
/// Query heads per KV head (24 / 2).
pub const G: usize = 12;
/// Cells per block.
pub const CHUNK: usize = 64;
pub const THREADS: usize = 256;

/// `qsa_decode_attn_scratch_floats`: partial accumulators, maxima and sums for `cap` selected cells.
pub fn scratch_floats(cap: i64, s: &QsaShapes) -> u64 {
    let chunks = (cap + CHUNK as i64 - 1) / CHUNK as i64;
    chunks as u64 * s.n_head as u64 * (HD as u64 + 2) + 64
}

pub fn n_chunks(cap: i64) -> i64 {
    (cap + CHUNK as i64 - 1) / CHUNK as i64
}

/// The score scale of the Original (`1.0f / sqrtf((float) HD)`), exactly 1/16.
pub const SCALE: f32 = 0.0625;

/// The head counts and the number of attended cells of one reference attention.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceAttentionShape {
    pub head_count: usize,
    pub kv_head_count: usize,
    pub attended_count: usize,
}

/// The scaled dot products of one query head with the keys of `kv_head` over every attended cell, in f64.
fn head_scores(query_head: &[f32], keys: &[f32], kv_head_count: usize, kv_head: usize) -> Vec<f64> {
    keys.chunks_exact(kv_head_count * HD)
        .map(|cell| {
            let key = &cell[kv_head * HD..][..HD];
            query_head.iter().zip(key).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() * f64::from(SCALE)
        })
        .collect()
}

/// Softmax GQA attention in f64. `q` is `[head_count][256]`; `k` and `v` are
/// `[attended_count][kv_head_count][256]` (dequantized, already in the domain the kernel sees). Returns
/// `[head_count][256]`.
pub fn reference(q: &[f32], k: &[f32], v: &[f32], shape: ReferenceAttentionShape) -> Vec<f64> {
    let ReferenceAttentionShape { head_count, kv_head_count, attended_count } = shape;
    assert_eq!(head_count % kv_head_count, 0);
    assert_eq!(q.len(), head_count * HD);
    assert_eq!(k.len(), attended_count * kv_head_count * HD);
    assert_eq!(v.len(), k.len());
    let group = head_count / kv_head_count;
    let mut out = vec![0f64; head_count * HD];
    if attended_count == 0 {
        return out;
    }
    for h in 0..head_count {
        let kvh = h / group;
        let scores = head_scores(&q[h * HD..][..HD], k, kv_head_count, kvh);
        let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        for (j, w) in weights.iter().enumerate() {
            let vr = &v[(j * kv_head_count + kvh) * HD..][..HD];
            for d in 0..HD {
                out[h * HD + d] += w / total * f64::from(vr[d]);
            }
        }
    }
    out
}

/// Relative L2 and max absolute error between a kernel output and a reference.
pub fn errors(got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut e2, mut r2, mut emax) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let e = f64::from(*g) - w;
        e2 += e * e;
        r2 += w * w;
        emax = emax.max(e.abs());
    }
    ((e2 / r2.max(1e-300)).sqrt(), emax)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_size_matches_the_original_formula() {
        let s = QsaShapes::real();
        assert_eq!(scratch_floats(70, &s), 2 * 24 * 258 + 64);
        assert_eq!(scratch_floats(2051, &s), 33 * 24 * 258 + 64);
        assert_eq!(n_chunks(64), 1);
        assert_eq!(n_chunks(65), 2);
    }

    #[test]
    fn uniform_scores_average_the_values() {
        let (nh, nkv, n) = (2, 1, 3);
        let q = vec![0.0f32; nh * HD];
        let k = vec![1.0f32; n * nkv * HD];
        let mut v = vec![0.0f32; n * nkv * HD];
        for j in 0..n {
            v[j * HD] = (j + 1) as f32; // 1, 2, 3
        }
        let shape = ReferenceAttentionShape { head_count: nh, kv_head_count: nkv, attended_count: n };
        let out = reference(&q, &k, &v, shape);
        assert!((out[0] - 2.0).abs() < 1e-12 && (out[HD] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn a_dominant_key_selects_its_value() {
        let (nh, nkv, n) = (1, 1, 2);
        let mut q = vec![0.0f32; HD];
        q[0] = 160.0;
        let mut k = vec![0.0f32; n * HD];
        k[0] = 1.0; // cell 0 aligned with q: score 10
        let mut v = vec![0.0f32; n * HD];
        v[0] = 5.0;
        v[HD] = -7.0;
        let shape = ReferenceAttentionShape { head_count: nh, kv_head_count: nkv, attended_count: n };
        let out = reference(&q, &k, &v, shape);
        assert!((out[0] - 5.0).abs() < 1e-3);
    }
}
