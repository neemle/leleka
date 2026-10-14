//! Numerical building blocks of the gpt-oss decoder, in f32 with the same definitions as llama.cpp
//! (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d): RMSNorm with a double-precision sum, YaRN
//! RoPE with the iterative angle recurrence, softmax with a learned sink, router top-k with softmax over
//! the selected logits, and the clamped gated activation of the experts. Written for Leleka.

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

pub fn attend_with_sink<'a>(
    head: Head<'_>,
    keys: impl Fn(usize) -> &'a [f32],
    values: impl Fn(usize) -> &'a [f32],
    positions: std::ops::Range<usize>,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let Head { query, scale, sink } = head;
    let n = positions.len();
    let mut max = sink;
    for (i, p) in positions.clone().enumerate() {
        let k = keys(p);
        let mut dot = 0.0f32;
        for (a, b) in query.iter().zip(k) {
            dot += a * b;
        }
        scores[i] = dot * scale;
        max = max.max(scores[i]);
    }
    let mut denom = (sink - max).exp();
    for s in &mut scores[..n] {
        *s = (*s - max).exp();
        denom += *s;
    }
    out.fill(0.0);
    for (i, p) in positions.enumerate() {
        let w = scores[i] / denom;
        for (o, v) in out.iter_mut().zip(values(p)) {
            *o += w * v;
        }
    }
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

    #[test]
    fn attention_with_a_huge_sink_attends_to_nothing_and_a_very_negative_sink_is_plain_softmax() {
        let q = [1.0f32, 0.0];
        let ks = [[1.0f32, 0.0], [0.0, 1.0], [2.0, 0.0]];
        let vs = [[1.0f32, 10.0], [2.0, 20.0], [3.0, 30.0]];
        let mut scores = [0.0f32; 3];
        let mut out = [0.0f32; 2];
        attend_with_sink(
            Head {
                query: &q,
                scale: 1.0,
                sink: 1000.0,
            },
            |p| &ks[p],
            |p| &vs[p],
            0..3,
            &mut scores,
            &mut out,
        );
        assert!(
            out.iter().all(|v| v.abs() < 1e-6),
            "sink absorbs all weight: {out:?}"
        );
        attend_with_sink(
            Head {
                query: &q,
                scale: 1.0,
                sink: -1000.0,
            },
            |p| &ks[p],
            |p| &vs[p],
            0..3,
            &mut scores,
            &mut out,
        );
        let e: Vec<f64> = [1.0f64, 0.0, 2.0].iter().map(|s| s.exp()).collect();
        let z: f64 = e.iter().sum();
        let expected0 = (e[0] * 1.0 + e[1] * 2.0 + e[2] * 3.0) / z;
        assert!((f64::from(out[0]) - expected0).abs() < 1e-5);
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
        let mut scores = [0.0f32; 6];
        let mut out = [0.0f32; 3];
        attend_with_sink(
            Head {
                query: &q,
                scale,
                sink,
            },
            |p| &ks[p],
            |p| &vs[p],
            1..6,
            &mut scores,
            &mut out,
        );
        let logits: Vec<f64> = (1..6)
            .map(|p| {
                (0..3)
                    .map(|d| f64::from(q[d]) * f64::from(ks[p][d]))
                    .sum::<f64>()
                    * f64::from(scale)
            })
            .collect();
        let m = logits.iter().cloned().fold(f64::from(sink), f64::max);
        let z: f64 =
            logits.iter().map(|l| (l - m).exp()).sum::<f64>() + (f64::from(sink) - m).exp();
        for d in 0..3 {
            let expected: f64 = (1..6)
                .map(|p| (logits[p - 1] - m).exp() / z * f64::from(vs[p][d]))
                .sum();
            assert!((f64::from(out[d]) - expected).abs() < 1e-5, "dim {d}");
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
