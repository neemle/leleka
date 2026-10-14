//! Numerical building blocks of the gpt-oss decoder, in f32 with the same definitions as llama.cpp
//! (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d): RMSNorm with a double-precision sum, YaRN
//! RoPE with the iterative angle recurrence, softmax with a learned sink, router top-k with softmax over
//! the selected logits, and the clamped gated activation of the experts. Written for Leleka.

use leleka_cpu_kernels::{Dispatch, KernelError};

/// `y = x / sqrt(mean(x^2) + eps) * weight`; the sum of squares is accumulated in f64 like ggml.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert!(x.len() == weight.len() && x.len() == out.len());
    let sum: f64 = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// Parameters of YaRN rotary embeddings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    pub freq_base: f32,
    /// `1 / scaling factor` (llama.cpp's `freq_scale`).
    pub freq_scale: f32,
    pub original_context: u32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Attention magnitude factor (1.0 for gpt-oss).
    pub attn_factor: f32,
}

impl Yarn {
    /// The values llama.cpp uses for gpt-oss: beta_fast 32, beta_slow 1, attention factor 1.
    pub fn gpt_oss(freq_base: f32, scaling_factor: f32, original_context: u32) -> Self {
        Self {
            freq_base,
            freq_scale: 1.0 / scaling_factor,
            original_context,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attn_factor: 1.0,
        }
    }

    fn corr_dim(&self, n_dims: usize, n_rot: f32) -> f32 {
        n_dims as f32 * (self.original_context as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * self.freq_base.ln())
    }

    /// Correction range `[low, high]` in rotary-pair index units.
    pub fn corr_dims(&self, n_dims: usize) -> [f32; 2] {
        let start = self.corr_dim(n_dims, self.beta_fast).floor();
        let end = self.corr_dim(n_dims, self.beta_slow).ceil();
        [start.max(0.0), end.min(n_dims as f32 - 1.0)]
    }

    /// `(cos, sin)` for each of the `n_dims / 2` rotary pairs at position `pos`, including the YaRN
    /// magnitude scale. The angle advances by repeated multiplication in f32, as ggml does.
    pub fn rotation(&self, pos: u32, n_dims: usize, out: &mut [(f32, f32)]) {
        debug_assert_eq!(out.len(), n_dims / 2);
        let corr = self.corr_dims(n_dims);
        let theta_scale = self.freq_base.powf(-2.0 / n_dims as f32);
        let mscale_total = self.attn_factor * (1.0 + 0.1 * (1.0 / self.freq_scale).ln());
        let mut theta_extrap = pos as f32;
        for (i, slot) in out.iter_mut().enumerate() {
            let i0 = 2 * i;
            let theta_interp = self.freq_scale * theta_extrap;
            let y = ((i0 / 2) as f32 - corr[0]) / (corr[1] - corr[0]).max(0.001);
            let ramp_mix = 1.0 - y.clamp(0.0, 1.0);
            let theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            *slot = (theta.cos() * mscale_total, theta.sin() * mscale_total);
            theta_extrap *= theta_scale;
        }
    }
}

/// Rotate one head vector in the NeoX layout: pair `i` is `(x[i], x[i + n/2])`.
pub fn rope_neox(head: &mut [f32], rotation: &[(f32, f32)]) {
    let half = head.len() / 2;
    debug_assert_eq!(rotation.len(), half);
    for (i, (c, s)) in rotation.iter().enumerate() {
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

/// Attention of one query head over cached keys/values with a learned sink logit.
///
/// `scores` is scratch of at least `positions` entries. The sink takes part in the softmax
/// normalisation but contributes no value (its column is dropped), as in gpt-oss.
/// One query head with its attention scale and learned sink logit.
pub struct Head<'q> {
    pub query: &'q [f32],
    pub scale: f32,
    pub sink: f32,
}

/// The attended part of a key/value cache for one KV head, stored as IEEE half floats: both slices begin
/// at the first attended position's slice of this head, and consecutive positions are `stride` elements apart.
pub struct KvRows<'a> {
    pub keys: &'a [u16],
    pub values: &'a [u16],
    pub stride: usize,
}

/// Attention of `head` over `n` cached positions (see [`attend_group_with_sink`]).
pub fn attend_with_sink(
    head: Head<'_>,
    kv: KvRows<'_>,
    n: usize,
    dispatch: &Dispatch,
    scores: &mut [f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    let Head { query, scale, sink } = head;
    attend_group_with_sink(
        Group {
            queries: query,
            sinks: &[sink],
            scale,
        },
        kv,
        n,
        dispatch,
        scores,
        out,
    )
}

/// The query heads that share one KV head (grouped-query attention): `queries` holds the heads one
/// after the other (`head_dim` floats each) and `sinks` one learned sink logit per head.
pub struct Group<'a> {
    pub queries: &'a [f32],
    pub sinks: &'a [f32],
    pub scale: f32,
}

/// Attention of a group of heads over `n` cached positions. `scores` is scratch of at least
/// `heads * n` entries and `out` receives `heads * head_dim` values. The keys and values are read once
/// for the whole group (the kernels block over positions); the softmax normalisation is applied once to
/// each head's weighted sum.
pub fn attend_group_with_sink(
    group: Group<'_>,
    kv: KvRows<'_>,
    n: usize,
    dispatch: &Dispatch,
    scores: &mut [f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    let Group {
        queries,
        sinks,
        scale,
    } = group;
    let heads = sinks.len();
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let scores = scores
        .get_mut(..heads * n)
        .ok_or(KernelError::LengthMismatch)?;
    dispatch.attn_scores(queries, heads, kv.keys, kv.stride, n, scale, scores)?;
    let mut inverse = [0.0f32; 32];
    let inverse = inverse
        .get_mut(..heads)
        .ok_or(KernelError::LengthMismatch)?;
    for (g, sink) in sinks.iter().enumerate() {
        let row = &mut scores[g * n..(g + 1) * n];
        let max = row.iter().fold(*sink, |m, s| m.max(*s));
        let denom = dispatch.exp_shift_sum(row, max)? + (sink - max).exp();
        inverse[g] = 1.0 / denom;
    }
    dispatch.attn_weighted_sum(scores, heads, n, kv.values, kv.stride, out)?;
    let hd = out.len() / heads;
    for (g, inv) in inverse.iter().enumerate() {
        for o in &mut out[g * hd..(g + 1) * hd] {
            *o *= inv;
        }
    }
    Ok(())
}

/// Indices of the `k` largest logits (ties go to the lower index) and the softmax over exactly
/// those logits, which is how gpt-oss weights its experts.
pub fn route_top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    order.truncate(k);
    let max = order
        .iter()
        .map(|i| logits[*i])
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = order.iter().map(|i| (logits[*i] - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    order.iter().zip(exps).map(|(i, e)| (*i, e / sum)).collect()
}

/// The expert activation of gpt-oss ("swiglu-oai" in ggml): the gate is clamped from above, the
/// linear part to `[-limit, limit]`, and `out = gate * sigmoid(alpha * gate) * (linear + 1)`.
pub fn swiglu_oai(gate: f32, linear: f32, alpha: f32, limit: f32) -> f32 {
    let x = gate.min(limit);
    let y = linear.clamp(-limit, limit);
    let sigmoid = 1.0 / (1.0 + (alpha * -x).exp());
    x * sigmoid * (1.0 + y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_an_f64_formula() {
        let x: Vec<f32> = (0..2880)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.07)
            .collect();
        let w: Vec<f32> = (0..2880).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let mut out = vec![0.0; 2880];
        rms_norm(&x, &w, 1e-5, &mut out);
        let mean: f64 = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / 2880.0;
        for i in 0..2880 {
            let expected = f64::from(x[i]) / (mean + 1e-5).sqrt() * f64::from(w[i]);
            assert!(
                (f64::from(out[i]) - expected).abs() <= 2e-6 * expected.abs().max(1.0),
                "element {i}"
            );
        }
    }

    #[test]
    fn yarn_correction_range_for_gpt_oss() {
        // n_dims 64, original context 4096, base 150000: values computed independently in f64.
        let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
        let corr = |n_rot: f64| {
            64.0 * (4096.0 / (n_rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * 150000f64.ln())
        };
        let expected = [corr(32.0).floor().max(0.0), corr(1.0).ceil().min(63.0)];
        let got = y.corr_dims(64);
        assert_eq!([f64::from(got[0]), f64::from(got[1])], expected);
        assert!(got[0] < got[1]);
    }

    #[test]
    fn rotation_at_position_zero_is_the_scaled_identity() {
        let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
        let mut r = vec![(0.0, 0.0); 32];
        y.rotation(0, 64, &mut r);
        let m = 1.0 + 0.1 * 32f32.ln();
        for (c, s) in r {
            assert!((c - m).abs() < 1e-6 && s.abs() < 1e-6);
        }
    }

    #[test]
    fn rotation_matches_the_closed_form_for_the_first_and_last_pairs() {
        let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
        let mut r = vec![(0.0, 0.0); 32];
        let pos = 1234u32;
        y.rotation(pos, 64, &mut r);
        let mscale = 1.0 + 0.1 * 32f64.ln();
        let corr = y.corr_dims(64);
        for i in [0usize, 5, 17, 31] {
            let extrap = f64::from(pos) * 150000f64.powf(-2.0 * i as f64 / 64.0);
            let ramp = 1.0
                - ((i as f64 - f64::from(corr[0]))
                    / (f64::from(corr[1]) - f64::from(corr[0])).max(0.001))
                .clamp(0.0, 1.0);
            let theta = extrap / 32.0 * (1.0 - ramp) + extrap * ramp;
            let (c, s) = r[i];
            // f32 angle recurrence versus the f64 closed form: allow the accumulated f32 error.
            assert!(
                (f64::from(c) - theta.cos() * mscale).abs() < 5e-3,
                "pair {i} cos"
            );
            assert!(
                (f64::from(s) - theta.sin() * mscale).abs() < 5e-3,
                "pair {i} sin"
            );
        }
    }

    #[test]
    fn rope_preserves_the_norm_up_to_the_magnitude_scale() {
        let y = Yarn::gpt_oss(150000.0, 32.0, 4096);
        let mut r = vec![(0.0, 0.0); 32];
        y.rotation(777, 64, &mut r);
        let mut head: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        let before: f32 = head.iter().map(|v| v * v).sum::<f32>().sqrt();
        rope_neox(&mut head, &r);
        let after: f32 = head.iter().map(|v| v * v).sum::<f32>().sqrt();
        let m = 1.0 + 0.1 * 32f32.ln();
        assert!((after / before - m).abs() < 1e-4);
    }

    fn flat<const N: usize>(rows: &[[f32; N]]) -> Vec<f32> {
        rows.iter().flatten().copied().collect()
    }

    /// Round to half precision and back: what the cache holds, so references can use the same values.
    fn round_half(values: &[f32]) -> Vec<f32> {
        values
            .iter()
            .map(|v| leleka_cpu_sys::simd::f16_to_f32(leleka_cpu_sys::simd::f32_to_f16(*v)))
            .collect()
    }

    fn to_bits(values: &[f32]) -> Vec<u16> {
        values
            .iter()
            .map(|v| leleka_cpu_sys::simd::f32_to_f16(*v))
            .collect()
    }

    /// Runs `attend_with_sink` at every kernel level this machine supports.
    fn attend_everywhere(
        query: &[f32],
        scale: f32,
        sink: f32,
        keys: &[f32],
        values: &[f32],
        stride: usize,
        n: usize,
    ) -> Vec<Vec<f32>> {
        let (keys, values) = (to_bits(keys), to_bits(values));
        let mut results = Vec::new();
        for isa in leleka_cpu_kernels::Isa::ALL {
            let Ok(dispatch) = Dispatch::with_isa(isa) else {
                continue;
            };
            let mut scores = vec![0.0f32; n.max(1)];
            let mut out = vec![9.0f32; query.len()];
            attend_with_sink(
                Head { query, scale, sink },
                KvRows {
                    keys: &keys,
                    values: &values,
                    stride,
                },
                n,
                &dispatch,
                &mut scores,
                &mut out,
            )
            .unwrap();
            results.push(out);
        }
        results
    }

    #[test]
    fn attention_with_a_huge_sink_attends_to_nothing_and_a_very_negative_sink_is_plain_softmax() {
        let q = [1.0f32, 0.0];
        let ks = flat(&[[1.0f32, 0.0], [0.0, 1.0], [2.0, 0.0]]);
        let vs = flat(&[[1.0f32, 10.0], [2.0, 20.0], [3.0, 30.0]]);
        for out in attend_everywhere(&q, 1.0, 1000.0, &ks, &vs, 2, 3) {
            assert!(
                out.iter().all(|v| v.abs() < 1e-6),
                "sink absorbs all weight: {out:?}"
            );
        }
        let e: Vec<f64> = [1.0f64, 0.0, 2.0].iter().map(|s| s.exp()).collect();
        let z: f64 = e.iter().sum();
        let expected0 = (e[0] * 1.0 + e[1] * 2.0 + e[2] * 3.0) / z;
        for out in attend_everywhere(&q, 1.0, -1000.0, &ks, &vs, 2, 3) {
            assert!((f64::from(out[0]) - expected0).abs() < 1e-5);
        }
    }

    #[test]
    fn attention_with_a_finite_sink_matches_an_f64_reference() {
        let q = [0.3f32, -0.7, 0.2];
        let ks: Vec<[f32; 3]> = (0..6)
            .map(|i| [(i as f32).sin(), (i as f32 * 0.5).cos(), 0.1 * i as f32])
            .collect();
        let vs: Vec<[f32; 3]> = (0..6).map(|i| [i as f32, -(i as f32), 1.0]).collect();
        let sink = 0.8f32;
        let scale = 0.125f32;
        // positions 1..6: the slices begin at position 1
        let (kf, vf) = (round_half(&flat(&ks)), round_half(&flat(&vs)));
        let logits: Vec<f64> = (1..6)
            .map(|p| {
                (0..3)
                    .map(|d| f64::from(q[d]) * f64::from(kf[p * 3 + d]))
                    .sum::<f64>()
                    * f64::from(scale)
            })
            .collect();
        let m = logits.iter().cloned().fold(f64::from(sink), f64::max);
        let z: f64 =
            logits.iter().map(|l| (l - m).exp()).sum::<f64>() + (f64::from(sink) - m).exp();
        for out in attend_everywhere(&q, scale, sink, &kf[3..], &vf[3..], 3, 5) {
            for d in 0..3 {
                let expected: f64 = (1..6)
                    .map(|p| (logits[p - 1] - m).exp() / z * f64::from(vf[p * 3 + d]))
                    .sum();
                assert!((f64::from(out[d]) - expected).abs() < 1e-5, "dim {d}");
            }
        }
    }

    #[test]
    fn a_group_of_heads_equals_the_same_heads_one_at_a_time() {
        let (hd, stride, n, heads) = (64usize, 128usize, 100usize, 4usize);
        let mut state = 0xABCDu64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.0
        };
        let queries: Vec<f32> = (0..heads * hd).map(|_| rnd()).collect();
        let sinks: Vec<f32> = (0..heads).map(|_| rnd()).collect();
        let ks: Vec<f32> = (0..(n - 1) * stride + hd).map(|_| rnd()).collect();
        let vs: Vec<f32> = (0..(n - 1) * stride + hd).map(|_| rnd()).collect();
        let (ks, vs) = (to_bits(&ks), to_bits(&vs));
        for isa in leleka_cpu_kernels::Isa::ALL {
            let Ok(dispatch) = Dispatch::with_isa(isa) else {
                continue;
            };
            let kv = || KvRows {
                keys: &ks,
                values: &vs,
                stride,
            };
            let mut grouped = vec![0.0f32; heads * hd];
            attend_group_with_sink(
                Group {
                    queries: &queries,
                    sinks: &sinks,
                    scale: 0.125,
                },
                kv(),
                n,
                &dispatch,
                &mut vec![0.0; heads * n],
                &mut grouped,
            )
            .unwrap();
            for g in 0..heads {
                let mut single = vec![0.0f32; hd];
                attend_with_sink(
                    Head {
                        query: &queries[g * hd..(g + 1) * hd],
                        scale: 0.125,
                        sink: sinks[g],
                    },
                    kv(),
                    n,
                    &dispatch,
                    &mut vec![0.0; n],
                    &mut single,
                )
                .unwrap();
                assert_eq!(
                    &grouped[g * hd..(g + 1) * hd],
                    &single[..],
                    "{isa} head {g}"
                );
            }
        }
    }
    #[test]
    fn attention_over_a_realistic_cache_agrees_across_kernel_levels() {
        // 64-wide heads at the cache stride of a KV head pair, 300 positions
        let (hd, stride, n) = (64usize, 128usize, 300usize);
        let mut state = 0x1234_5678u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        };
        let q: Vec<f32> = (0..hd).map(|_| rnd()).collect();
        let ks: Vec<f32> = round_half(
            &(0..(n - 1) * stride + hd)
                .map(|_| rnd())
                .collect::<Vec<_>>(),
        );
        let vs: Vec<f32> = round_half(
            &(0..(n - 1) * stride + hd)
                .map(|_| rnd())
                .collect::<Vec<_>>(),
        );
        let results = attend_everywhere(&q, 0.125, 0.5, &ks, &vs, stride, n);
        assert!(!results.is_empty());
        for out in &results[1..] {
            for (a, b) in results[0].iter().zip(out) {
                assert!((a - b).abs() < 2e-5 * (1.0 + a.abs()), "{a} vs {b}");
            }
        }
        // against an f64 softmax
        let scale = 0.125f64;
        let logits: Vec<f64> = (0..n)
            .map(|i| {
                (0..hd)
                    .map(|j| f64::from(q[j]) * f64::from(ks[i * stride + j]))
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let m = logits.iter().cloned().fold(0.5f64, f64::max);
        let z: f64 = logits.iter().map(|l| (l - m).exp()).sum::<f64>() + (0.5f64 - m).exp();
        for j in 0..hd {
            let expected: f64 = (0..n)
                .map(|i| (logits[i] - m).exp() / z * f64::from(vs[i * stride + j]))
                .sum();
            assert!(
                (f64::from(results[0][j]) - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                "column {j}"
            );
        }
    }
    #[test]
    fn routing_picks_the_largest_logits_and_softmaxes_only_those() {
        let logits = [0.1f32, 2.0, -1.0, 2.0, 0.5, 1.0];
        let r = route_top_k(&logits, 3);
        assert_eq!(r.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 3, 5]);
        let sum: f32 = r.iter().map(|(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        let e: Vec<f64> = [2.0f64, 2.0, 1.0].iter().map(|v| v.exp()).collect();
        let z: f64 = e.iter().sum();
        assert!((f64::from(r[0].1) - e[0] / z).abs() < 1e-6);
        assert!((f64::from(r[2].1) - e[2] / z).abs() < 1e-6);
    }

    #[test]
    fn swiglu_oai_matches_the_definition_including_both_clamps() {
        let f = |g: f64, l: f64| {
            let x = g.min(7.0);
            let y = l.clamp(-7.0, 7.0);
            x * (1.0 / (1.0 + (-1.702 * x).exp())) * (y + 1.0)
        };
        for (g, l) in [
            (0.0, 0.0),
            (1.0, 2.0),
            (-3.0, 0.5),
            (9.0, 1.0),
            (2.0, 20.0),
            (2.0, -20.0),
            (-20.0, 3.0),
        ] {
            let got = f64::from(swiglu_oai(g as f32, l as f32, 1.702, 7.0));
            assert!(
                (got - f(g, l)).abs() < 1e-5 * f(g, l).abs().max(1.0),
                "gate {g} linear {l}"
            );
        }
        // The gate is clamped only from above.
        assert!(swiglu_oai(-50.0, 1.0, 1.702, 7.0).abs() < 1e-6);
    }
}
