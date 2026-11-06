//! The independent f64 reference forward pass (quantization, matrix product, norm, RoPE).

#[allow(unused_imports)]
use super::*;

/// YaRN rotation of one head at `pos`, written from the definition with no recurrence.
pub(super) fn rope_ref(head: &mut [f64], pos: usize) {
    let n = HD as f64;
    let base = f64::from(BASE);
    let corr = |rot: f64| n * (f64::from(ORIG_CTX) / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
    let low = corr(32.0).floor().max(0.0);
    let high = corr(1.0).ceil().min(n - 1.0);
    let freq_scale = 1.0 / f64::from(FACTOR);
    let mscale = 1.0 + 0.1 * (1.0 / freq_scale).ln();
    let half = HD / 2;
    for i in 0..half {
        let extrap = pos as f64 * base.powf(-2.0 * i as f64 / n);
        let interp = freq_scale * extrap;
        let ramp = 1.0 - ((i as f64 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
        let theta = interp * (1.0 - ramp) + extrap * ramp;
        let (c, s) = (theta.cos() * mscale, theta.sin() * mscale);
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

/// A value as the half-precision cache holds it.
pub(super) fn half_round(x: f64) -> f64 {
    f64::from(leleka_cpu_sys::simd::f16_to_f32(leleka_cpu_sys::simd::f32_to_f16(
        x as f32,
    )))
}

/// The reference's half precision keys and values per layer, one entry per position.
struct RefCache {
    ks: Vec<Vec<Vec<f64>>>,
    vs: Vec<Vec<Vec<f64>>>,
}

pub(super) fn reference_logits(w: &World, tokens: &[u32]) -> Vec<Vec<f64>> {
    let mut cache = RefCache {
        ks: vec![Vec::new(); BLOCKS],
        vs: vec![Vec::new(); BLOCKS],
    };
    let mut all = Vec::new();
    for (pos, tok) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = w.embd[*tok as usize * E..(*tok as usize + 1) * E]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        for (l, layer) in w.layers.iter().enumerate() {
            let h = quant_roundtrip(&rms(&x, &layer.attn_norm));
            let attn = attention_ref(layer, &mut cache, l, pos, &h);
            let proj = matvec(&layer.wo, QW, &quant_roundtrip(&attn), Some(&layer.bo));
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }
            let moe = moe_ref(layer, &rms(&x, &layer.post_norm));
            for (xi, mo) in x.iter_mut().zip(&moe) {
                *xi += mo;
            }
        }
        let h = quant_roundtrip(&rms(&x, &w.output_norm));
        all.push(matvec(&w.output, E, &h, None));
    }
    all
}

/// The rotated query of layer `l` at `pos`; the position's rotated key and value go into the cache as half precision.
fn project_qkv_ref(layer: &RefLayer, cache: &mut RefCache, l: usize, pos: usize, h: &[f64]) -> Vec<f64> {
    let mut q = matvec(&layer.wq, E, h, Some(&layer.bq));
    let mut k = matvec(&layer.wk, E, h, Some(&layer.bk));
    let v = matvec(&layer.wv, E, h, Some(&layer.bv));
    for head in q.chunks_mut(HD) {
        rope_ref(head, pos);
    }
    for head in k.chunks_mut(HD) {
        rope_ref(head, pos);
    }
    // the decoder's cache holds half precision, so the reference does too
    cache.ks[l].push(k.iter().map(|x| half_round(*x)).collect());
    cache.vs[l].push(v.iter().map(|x| half_round(*x)).collect());
    q
}

/// Attention of layer `l` at `pos`: appends the position's half precision key and value to the cache.
fn attention_ref(layer: &RefLayer, cache: &mut RefCache, l: usize, pos: usize, h: &[f64]) -> Vec<f64> {
    let q = project_qkv_ref(layer, cache, l, pos, h);
    let mut attn = vec![0.0f64; QW];
    let first = if l.is_multiple_of(2) {
        (pos + 1).saturating_sub(WINDOW)
    } else {
        0
    };
    for head in 0..HEADS {
        let out = attend_head_ref(layer, cache, l, (first, pos), (&q, head));
        attn[head * HD..(head + 1) * HD].copy_from_slice(&out);
    }
    attn
}

/// One query head over the cached positions `first..=pos` with its sink: the softmax-weighted values.
fn attend_head_ref(
    layer: &RefLayer,
    cache: &RefCache,
    l: usize,
    (first, pos): (usize, usize),
    (q, head): (&[f64], usize),
) -> Vec<f64> {
    let kvh = head / (HEADS / KV_HEADS);
    let qh = &q[head * HD..(head + 1) * HD];
    let mut logits: Vec<f64> = (first..=pos)
        .map(|p| (0..HD).map(|d| qh[d] * cache.ks[l][p][kvh * HD + d]).sum::<f64>() / (HD as f64).sqrt())
        .collect();
    let sink = f64::from(layer.sinks[head]);
    let m = logits.iter().cloned().fold(sink, f64::max);
    let z: f64 = logits.iter().map(|s| (s - m).exp()).sum::<f64>() + (sink - m).exp();
    for s in &mut logits {
        *s = (*s - m).exp() / z;
    }
    (0..HD)
        .map(|d| {
            (first..=pos)
                .map(|p| logits[p - first] * cache.vs[l][p][kvh * HD + d])
                .sum()
        })
        .collect()
}

/// The experts a token is routed to, best first, and the softmax-normalised weight of each.
fn route_ref(layer: &RefLayer, h: &[f64]) -> Vec<(usize, f64)> {
    let router: Vec<f64> = (0..NEXP)
        .map(|e| {
            (0..E).map(|i| f64::from(layer.router_w[e * E + i]) * h[i]).sum::<f64>() + f64::from(layer.router_b[e])
        })
        .collect();
    let mut order: Vec<usize> = (0..NEXP).collect();
    order.sort_by(|a, b| router[*b].total_cmp(&router[*a]).then(a.cmp(b)));
    order.truncate(USED);
    let m = order.iter().map(|i| router[*i]).fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = order.iter().map(|i| (router[*i] - m).exp()).sum();
    order.iter().map(|ex| (*ex, (router[*ex] - m).exp() / z)).collect()
}

/// The mixture-of-experts output for the normalised hidden state `h`.
fn moe_ref(layer: &RefLayer, h: &[f64]) -> Vec<f64> {
    let hq = quant_roundtrip(h);
    let mut moe = vec![0.0f64; E];
    for (ex, wgt) in route_ref(layer, h) {
        let down = expert_ref(layer, ex, &hq);
        for (mo, dv) in moe.iter_mut().zip(&down) {
            *mo += wgt * dv;
        }
    }
    moe
}

/// One expert: gate and up products, the clamped gated activation, the down projection.
fn expert_ref(layer: &RefLayer, ex: usize, hq: &[f64]) -> Vec<f64> {
    let gate = matvec(
        &layer.gate[ex * FF * E..(ex + 1) * FF * E],
        E,
        hq,
        Some(&layer.gate_b[ex * FF..(ex + 1) * FF]),
    );
    let up = matvec(
        &layer.up[ex * FF * E..(ex + 1) * FF * E],
        E,
        hq,
        Some(&layer.up_b[ex * FF..(ex + 1) * FF]),
    );
    let act: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| {
            let xg = g.min(7.0);
            let y = u.clamp(-7.0, 7.0);
            xg * (1.0 / (1.0 + (-1.702 * xg).exp())) * (y + 1.0)
        })
        .collect();
    matvec(
        &layer.down[ex * E * FF..(ex + 1) * E * FF],
        FF,
        &quant_roundtrip(&act),
        Some(&layer.down_b[ex * E..(ex + 1) * E]),
    )
}

pub(super) fn quant_roundtrip(x: &[f64]) -> Vec<f64> {
    let xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    oracle::dequantize_q8_0(&oracle::quantize_q8_0(&xf))
        .iter()
        .map(|v| f64::from(*v))
        .collect()
}

pub(super) fn matvec(w: &[f32], cols: usize, x: &[f64], bias: Option<&[f32]>) -> Vec<f64> {
    (0..w.len() / cols)
        .map(|r| {
            (0..cols).map(|c| f64::from(w[r * cols + c]) * x[c]).sum::<f64>() + bias.map_or(0.0, |b| f64::from(b[r]))
        })
        .collect()
}

pub(super) fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(EPS)).sqrt();
    x.iter().zip(w).map(|(v, w)| v * scale * f64::from(*w)).collect()
}
