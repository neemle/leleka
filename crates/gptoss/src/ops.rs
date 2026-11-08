//! Numerical building blocks of the gpt-oss decoder, in f32 with the same definitions as llama.cpp
//! (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d): RMSNorm with a double-precision sum, YaRN
//! RoPE with the iterative angle recurrence, softmax with a learned sink, router top-k with softmax over
//! the selected logits, and the clamped gated activation of the experts. Written for Leleka.

use leleka_cpu_kernels::{AttnShape, Dispatch, KernelError, ScoreSpec};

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
/// at the first attended position's slice of this head, consecutive positions are `stride` elements apart
/// and `n` positions are attended.
pub struct KvRows<'a> {
    pub keys: &'a [u16],
    pub values: &'a [u16],
    pub stride: usize,
    pub n: usize,
}

/// Attention of `head` over the `kv.n` cached positions (see [`attend_group_with_sink`]).
pub fn attend_with_sink(
    head: Head<'_>,
    kv: KvRows<'_>,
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

/// Attention of a group of heads over the `kv.n` cached positions. `scores` is scratch of at least
/// `heads * n` entries and `out` receives `heads * head_dim` values. The keys and values are read once
/// for the whole group (the kernels block over positions); the softmax normalisation is applied once to
/// each head's weighted sum.
pub fn attend_group_with_sink(
    group: Group<'_>,
    kv: KvRows<'_>,
    dispatch: &Dispatch,
    scores: &mut [f32],
    out: &mut [f32],
) -> Result<(), KernelError> {
    let (heads, n) = (group.sinks.len(), kv.n);
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let scores = scores
        .get_mut(..heads * n)
        .ok_or(KernelError::LengthMismatch)?;
    let shape = AttnShape { heads, n, stride: kv.stride };
    dispatch.attn_scores(group.queries, kv.keys, ScoreSpec { shape, scale: group.scale }, scores)?;
    let mut inverse = [0.0f32; 32];
    let inverse = inverse
        .get_mut(..heads)
        .ok_or(KernelError::LengthMismatch)?;
    softmax_scores_in_place(dispatch, group.sinks, scores, n, inverse)?;
    dispatch.attn_weighted_sum(scores, kv.values, shape, out)?;
    scale_heads_by_inverse(out, inverse);
    Ok(())
}

/// Per head: replaces the `n` scores by `exp(score - max)` in place (the row maximum includes the sink logit) and
/// writes the reciprocal of the softmax denominator over those scores and the sink into `inverse`.
#[inline(always)]
fn softmax_scores_in_place(
    dispatch: &Dispatch,
    sinks: &[f32],
    scores: &mut [f32],
    n: usize,
    inverse: &mut [f32],
) -> Result<(), KernelError> {
    for (g, sink) in sinks.iter().enumerate() {
        let row = &mut scores[g * n..(g + 1) * n];
        let max = row.iter().fold(*sink, |m, s| m.max(*s));
        let denom = dispatch.exp_shift_sum(row, max)? + (sink - max).exp();
        inverse[g] = 1.0 / denom;
    }
    Ok(())
}

/// The softmax normalisation: each head's `out` row (`out.len() / heads` values) times its reciprocal denominator.
#[inline(always)]
fn scale_heads_by_inverse(out: &mut [f32], inverse: &[f32]) {
    let hd = out.len() / inverse.len();
    for (g, inv) in inverse.iter().enumerate() {
        for o in &mut out[g * hd..(g + 1) * hd] {
            *o *= inv;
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
mod tests;
