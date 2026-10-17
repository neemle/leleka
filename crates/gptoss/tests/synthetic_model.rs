//! End-to-end test on a tiny synthetic gpt-oss: random weights quantized by ggml's own reference
//! quantizers, run through the decoder, and compared with an INDEPENDENT f64 implementation written in
//! this file from the dequantized weights (closed-form RoPE, plain loops, no shared code with the
//! decoder). Activations are quantized to Q8_0 at the same points in both, using ggml's reference.
//!
//! This tests that the decoder implements the maths as specified in this repository's notes; whether
//! that maths equals the real model's is tested separately against the llama.cpp oracle.

use leleka_cpu_kernels::Dispatch;
use leleka_cpu_sys::oracle;
use leleka_gguf::Gguf;
use leleka_gptoss::{Model, State};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gauss(&mut self, scale: f32) -> f32 {
        let (a, b) = (self.unit(), self.unit());
        (((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.gauss(scale)).collect()
    }
}

// Tiny configuration.
const BLOCKS: usize = 2;
const E: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 16;
const NEXP: usize = 4;
const USED: usize = 2;
const FF: usize = 64;
const WINDOW: usize = 3;
const VOCAB: usize = 96;
const BASE: f32 = 10000.0;
const FACTOR: f32 = 4.0;
const ORIG_CTX: u32 = 32;
const EPS: f32 = 1e-5;
const QW: usize = HEADS * HD;
const KW: usize = KV_HEADS * HD;

struct Tensor {
    name: String,
    dims: Vec<u64>,
    code: u32,
    bytes: Vec<u8>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn kv_u32(out: &mut Vec<u8>, key: &str, v: u32) {
    put_str(out, key);
    out.extend(4u32.to_le_bytes());
    out.extend(v.to_le_bytes());
}

fn kv_f32(out: &mut Vec<u8>, key: &str, v: f32) {
    put_str(out, key);
    out.extend(6u32.to_le_bytes());
    out.extend(v.to_le_bytes());
}

fn kv_str(out: &mut Vec<u8>, key: &str, v: &str) {
    put_str(out, key);
    out.extend(8u32.to_le_bytes());
    put_str(out, v);
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn build_gguf(tensors: &[Tensor]) -> Vec<u8> {
    let mut kvs = Vec::new();
    let u32_keys: [(&str, u32); 12] = [
        ("gpt-oss.block_count", BLOCKS as u32),
        ("gpt-oss.context_length", 64),
        ("gpt-oss.embedding_length", E as u32),
        ("gpt-oss.attention.head_count", HEADS as u32),
        ("gpt-oss.attention.head_count_kv", KV_HEADS as u32),
        ("gpt-oss.attention.key_length", HD as u32),
        ("gpt-oss.attention.value_length", HD as u32),
        ("gpt-oss.attention.sliding_window", WINDOW as u32),
        ("gpt-oss.expert_count", NEXP as u32),
        ("gpt-oss.expert_used_count", USED as u32),
        ("gpt-oss.expert_feed_forward_length", FF as u32),
        ("gpt-oss.rope.scaling.original_context_length", ORIG_CTX),
    ];
    kv_str(&mut kvs, "general.architecture", "gpt-oss");
    for (key, value) in u32_keys {
        kv_u32(&mut kvs, key, value);
    }
    kv_f32(&mut kvs, "gpt-oss.attention.layer_norm_rms_epsilon", EPS);
    kv_f32(&mut kvs, "gpt-oss.rope.freq_base", BASE);
    kv_f32(&mut kvs, "gpt-oss.rope.scaling.factor", FACTOR);
    kv_str(&mut kvs, "gpt-oss.rope.scaling.type", "yarn");
    // 1 architecture + 12 integers + 3 floats + 1 scaling type
    let count = 1 + u32_keys.len() as u64 + 3 + 1;

    let mut infos = Vec::new();
    let mut data = Vec::new();
    for t in tensors {
        while data.len() % 32 != 0 {
            data.push(0);
        }
        put_str(&mut infos, &t.name);
        infos.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            infos.extend(d.to_le_bytes());
        }
        infos.extend(t.code.to_le_bytes());
        infos.extend((data.len() as u64).to_le_bytes());
        data.extend(&t.bytes);
    }
    let mut out = Vec::new();
    out.extend(b"GGUF");
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend(&kvs);
    out.extend(&infos);
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend(&data);
    out
}

/// Dequantized (reference-side) copies of a layer's weights.
struct RefLayer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
    sinks: Vec<f32>,
    post_norm: Vec<f32>,
    router_w: Vec<f32>,
    router_b: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    gate_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
}

struct World {
    file: Vec<u8>,
    embd: Vec<f32>,
    output: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<RefLayer>,
}

fn q8(t: &mut Vec<Tensor>, name: &str, dims: &[u64], w: &[f32]) -> Vec<f32> {
    let bytes = oracle::quantize_q8_0(w);
    let deq = oracle::dequantize_q8_0(&bytes);
    t.push(Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        code: 8,
        bytes,
    });
    deq
}

fn mx(t: &mut Vec<Tensor>, name: &str, dims: &[u64], w: &[f32]) -> Vec<f32> {
    let bytes = oracle::quantize_mxfp4(w);
    let deq = oracle::dequantize_mxfp4(&bytes);
    t.push(Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        code: 39,
        bytes,
    });
    deq
}

fn f32t(t: &mut Vec<Tensor>, name: &str, dims: &[u64], w: Vec<f32>) -> Vec<f32> {
    t.push(Tensor {
        name: name.into(),
        dims: dims.to_vec(),
        code: 0,
        bytes: f32_bytes(&w),
    });
    w
}

fn build_world(seed: u64) -> World {
    let mut r = Lcg(seed);
    let mut t = Vec::new();
    let embd = q8(
        &mut t,
        "token_embd.weight",
        &[E as u64, VOCAB as u64],
        &r.vec(E * VOCAB, 0.5),
    );
    let output = q8(
        &mut t,
        "output.weight",
        &[E as u64, VOCAB as u64],
        &r.vec(E * VOCAB, 0.5),
    );
    let output_norm = f32t(
        &mut t,
        "output_norm.weight",
        &[E as u64],
        (0..E).map(|_| 1.0 + r.gauss(0.1)).collect(),
    );
    let mut layers = Vec::new();
    for l in 0..BLOCKS {
        let n = |s: &str| format!("blk.{l}.{s}");
        layers.push(RefLayer {
            attn_norm: f32t(
                &mut t,
                &n("attn_norm.weight"),
                &[E as u64],
                (0..E).map(|_| 1.0 + r.gauss(0.1)).collect(),
            ),
            wq: q8(
                &mut t,
                &n("attn_q.weight"),
                &[E as u64, QW as u64],
                &r.vec(E * QW, 0.3),
            ),
            wk: q8(
                &mut t,
                &n("attn_k.weight"),
                &[E as u64, KW as u64],
                &r.vec(E * KW, 0.3),
            ),
            wv: q8(
                &mut t,
                &n("attn_v.weight"),
                &[E as u64, KW as u64],
                &r.vec(E * KW, 0.3),
            ),
            wo: q8(
                &mut t,
                &n("attn_output.weight"),
                &[QW as u64, E as u64],
                &r.vec(QW * E, 0.3),
            ),
            bq: f32t(&mut t, &n("attn_q.bias"), &[QW as u64], r.vec(QW, 0.1)),
            bk: f32t(&mut t, &n("attn_k.bias"), &[KW as u64], r.vec(KW, 0.1)),
            bv: f32t(&mut t, &n("attn_v.bias"), &[KW as u64], r.vec(KW, 0.1)),
            bo: f32t(&mut t, &n("attn_output.bias"), &[E as u64], r.vec(E, 0.1)),
            sinks: f32t(
                &mut t,
                &n("attn_sinks.weight"),
                &[HEADS as u64],
                r.vec(HEADS, 1.0),
            ),
            post_norm: f32t(
                &mut t,
                &n("post_attention_norm.weight"),
                &[E as u64],
                (0..E).map(|_| 1.0 + r.gauss(0.1)).collect(),
            ),
            router_w: f32t(
                &mut t,
                &n("ffn_gate_inp.weight"),
                &[E as u64, NEXP as u64],
                r.vec(E * NEXP, 0.5),
            ),
            router_b: f32t(
                &mut t,
                &n("ffn_gate_inp.bias"),
                &[NEXP as u64],
                r.vec(NEXP, 0.2),
            ),
            gate: mx(
                &mut t,
                &n("ffn_gate_exps.weight"),
                &[E as u64, FF as u64, NEXP as u64],
                &r.vec(E * FF * NEXP, 0.4),
            ),
            up: mx(
                &mut t,
                &n("ffn_up_exps.weight"),
                &[E as u64, FF as u64, NEXP as u64],
                &r.vec(E * FF * NEXP, 0.4),
            ),
            down: mx(
                &mut t,
                &n("ffn_down_exps.weight"),
                &[FF as u64, E as u64, NEXP as u64],
                &r.vec(FF * E * NEXP, 0.4),
            ),
            gate_b: f32t(
                &mut t,
                &n("ffn_gate_exps.bias"),
                &[FF as u64, NEXP as u64],
                r.vec(FF * NEXP, 0.1),
            ),
            up_b: f32t(
                &mut t,
                &n("ffn_up_exps.bias"),
                &[FF as u64, NEXP as u64],
                r.vec(FF * NEXP, 0.1),
            ),
            down_b: f32t(
                &mut t,
                &n("ffn_down_exps.bias"),
                &[E as u64, NEXP as u64],
                r.vec(E * NEXP, 0.1),
            ),
        });
    }
    World {
        file: build_gguf(&t),
        embd,
        output,
        output_norm,
        layers,
    }
}

// ---------------------------------------------------------------- independent f64 reference ----

fn quant_roundtrip(x: &[f64]) -> Vec<f64> {
    let xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    oracle::dequantize_q8_0(&oracle::quantize_q8_0(&xf))
        .iter()
        .map(|v| f64::from(*v))
        .collect()
}

fn matvec(w: &[f32], cols: usize, x: &[f64], bias: Option<&[f32]>) -> Vec<f64> {
    (0..w.len() / cols)
        .map(|r| {
            (0..cols)
                .map(|c| f64::from(w[r * cols + c]) * x[c])
                .sum::<f64>()
                + bias.map_or(0.0, |b| f64::from(b[r]))
        })
        .collect()
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + f64::from(EPS)).sqrt();
    x.iter()
        .zip(w)
        .map(|(v, w)| v * scale * f64::from(*w))
        .collect()
}

/// YaRN rotation of one head at `pos`, written from the definition with no recurrence.
fn rope_ref(head: &mut [f64], pos: usize) {
    let n = HD as f64;
    let base = f64::from(BASE);
    let corr = |rot: f64| {
        n * (f64::from(ORIG_CTX) / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
    };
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
fn half_round(x: f64) -> f64 {
    f64::from(leleka_cpu_sys::simd::f16_to_f32(
        leleka_cpu_sys::simd::f32_to_f16(x as f32),
    ))
}

fn reference_logits(w: &World, tokens: &[u32]) -> Vec<Vec<f64>> {
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); BLOCKS];
    let mut vs: Vec<Vec<Vec<f64>>> = vec![Vec::new(); BLOCKS];
    let mut all = Vec::new();
    for (pos, tok) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = w.embd[*tok as usize * E..(*tok as usize + 1) * E]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        for (l, layer) in w.layers.iter().enumerate() {
            let h = quant_roundtrip(&rms(&x, &layer.attn_norm));
            let mut q = matvec(&layer.wq, E, &h, Some(&layer.bq));
            let mut k = matvec(&layer.wk, E, &h, Some(&layer.bk));
            let v = matvec(&layer.wv, E, &h, Some(&layer.bv));
            for head in q.chunks_mut(HD) {
                rope_ref(head, pos);
            }
            for head in k.chunks_mut(HD) {
                rope_ref(head, pos);
            }
            // the decoder's cache holds half precision, so the reference does too
            ks[l].push(k.iter().map(|x| half_round(*x)).collect());
            vs[l].push(v.iter().map(|x| half_round(*x)).collect());
            let mut attn = vec![0.0f64; QW];
            let first = if l % 2 == 0 {
                (pos + 1).saturating_sub(WINDOW)
            } else {
                0
            };
            for head in 0..HEADS {
                let kvh = head / (HEADS / KV_HEADS);
                let qh = &q[head * HD..(head + 1) * HD];
                let mut logits: Vec<f64> = (first..=pos)
                    .map(|p| {
                        (0..HD).map(|d| qh[d] * ks[l][p][kvh * HD + d]).sum::<f64>()
                            / (HD as f64).sqrt()
                    })
                    .collect();
                let sink = f64::from(layer.sinks[head]);
                let m = logits.iter().cloned().fold(sink, f64::max);
                let z: f64 = logits.iter().map(|s| (s - m).exp()).sum::<f64>() + (sink - m).exp();
                for s in &mut logits {
                    *s = (*s - m).exp() / z;
                }
                for d in 0..HD {
                    attn[head * HD + d] = (first..=pos)
                        .map(|p| logits[p - first] * vs[l][p][kvh * HD + d])
                        .sum();
                }
            }
            let proj = matvec(&layer.wo, QW, &quant_roundtrip(&attn), Some(&layer.bo));
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }

            let h = rms(&x, &layer.post_norm);
            let router: Vec<f64> = (0..NEXP)
                .map(|e| {
                    (0..E)
                        .map(|i| f64::from(layer.router_w[e * E + i]) * h[i])
                        .sum::<f64>()
                        + f64::from(layer.router_b[e])
                })
                .collect();
            let mut order: Vec<usize> = (0..NEXP).collect();
            order.sort_by(|a, b| router[*b].total_cmp(&router[*a]).then(a.cmp(b)));
            order.truncate(USED);
            let m = order
                .iter()
                .map(|i| router[*i])
                .fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = order.iter().map(|i| (router[*i] - m).exp()).sum();
            let hq = quant_roundtrip(&h);
            let mut moe = vec![0.0f64; E];
            for ex in &order {
                let wgt = (router[*ex] - m).exp() / z;
                let gate = matvec(
                    &layer.gate[ex * FF * E..(ex + 1) * FF * E],
                    E,
                    &hq,
                    Some(&layer.gate_b[ex * FF..(ex + 1) * FF]),
                );
                let up = matvec(
                    &layer.up[ex * FF * E..(ex + 1) * FF * E],
                    E,
                    &hq,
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
                let down = matvec(
                    &layer.down[ex * E * FF..(ex + 1) * E * FF],
                    FF,
                    &quant_roundtrip(&act),
                    Some(&layer.down_b[ex * E..(ex + 1) * E]),
                );
                for (mo, dv) in moe.iter_mut().zip(&down) {
                    *mo += wgt * dv;
                }
            }
            for (xi, mo) in x.iter_mut().zip(&moe) {
                *xi += mo;
            }
        }
        let h = quant_roundtrip(&rms(&x, &w.output_norm));
        all.push(matvec(&w.output, E, &h, None));
    }
    all
}

// ------------------------------------------------------------------------------------ tests ----

fn run_decoder(w: &World, tokens: &[u32], dispatch: Dispatch, threads: usize) -> Vec<Vec<f32>> {
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(
        std::sync::Arc::new(w.file.clone()),
        &gguf,
        dispatch,
        threads,
    )
    .unwrap();
    let mut state = State::new(&model.config, 16);
    tokens
        .iter()
        .enumerate()
        .map(|(pos, t)| {
            model.forward(&mut state, *t, pos).unwrap();
            state.logits.clone()
        })
        .collect()
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .fold(0, |b, (i, x)| if *x > v[b] { i } else { b })
}

#[test]
fn decoder_matches_the_independent_f64_reference() {
    let tokens = [5u32, 17, 3, 42, 9, 60, 11, 30];
    for seed in [1u64, 2, 3] {
        let w = build_world(seed);
        let reference = reference_logits(&w, &tokens);
        let ours = run_decoder(&w, &tokens, Dispatch::best(), 1);
        let mut worst = 0.0f64;
        for (pos, (r, o)) in reference.iter().zip(&ours).enumerate() {
            let range = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (rv, ov) in r.iter().zip(o) {
                let rel = (rv - f64::from(*ov)).abs() / range;
                worst = worst.max(rel);
                assert!(
                    rel < 5e-3,
                    "seed {seed} position {pos}: logit {ov} vs reference {rv} (range {range})"
                );
            }
            // The greedy token must agree unless the top two logits are closer than the tolerance.
            let mut sorted = r.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] > 2.0 * 5e-3 * range {
                let oarg = o
                    .iter()
                    .enumerate()
                    .fold(0, |b, (i, x)| if *x > o[b] { i } else { b });
                assert_eq!(oarg, argmax(r), "seed {seed} position {pos}");
            }
        }
        eprintln!("seed {seed}: worst relative logit difference {worst:.2e}");
    }
}

#[test]
fn every_instruction_set_level_and_thread_count_gives_the_same_logits() {
    let tokens = [7u32, 21, 33, 2, 50, 77];
    let w = build_world(9);
    let baseline = run_decoder(
        &w,
        &tokens,
        Dispatch::with_isa(leleka_cpu_kernels::Isa::Scalar).unwrap(),
        1,
    );
    for isa in leleka_cpu_kernels::Isa::ALL {
        let Ok(d) = Dispatch::with_isa(isa) else {
            continue;
        };
        for threads in [1usize, 3] {
            let got = run_decoder(&w, &tokens, d, threads);
            for (pos, (a, b)) in baseline.iter().zip(&got).enumerate() {
                let range = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= 1e-4 * range,
                        "level {isa} threads {threads} position {pos}: {x} vs {y}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_sliding_window_changes_the_result_once_the_context_exceeds_it() {
    // With the same weights, a token at position 6 (window 3) must depend on tokens outside the
    // window through the full-attention layer, but changing a token outside both windows' reach in
    // the sliding layer alone cannot be isolated; instead check the decoder reacts to early tokens.
    let w = build_world(4);
    let a = run_decoder(&w, &[5, 17, 3, 42, 9, 60, 11], Dispatch::best(), 1);
    let b = run_decoder(&w, &[6, 17, 3, 42, 9, 60, 11], Dispatch::best(), 1);
    let last = a.len() - 1;
    let diff: f32 = a[last]
        .iter()
        .zip(&b[last])
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        diff > 1e-3,
        "an early token must still influence a late position through the full layer"
    );
}

#[test]
fn context_overflow_and_bad_tokens_are_errors() {
    let w = build_world(5);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(
        std::sync::Arc::new(w.file.clone()),
        &gguf,
        Dispatch::best(),
        1,
    )
    .unwrap();
    let mut state = State::new(&model.config, 2);
    assert!(model.forward(&mut state, 1, 0).is_ok());
    assert!(model.forward(&mut state, 1, 1).is_ok());
    assert!(matches!(
        model.forward(&mut state, 1, 2),
        Err(leleka_gptoss::ModelError::ContextFull { .. })
    ));
    assert!(matches!(
        model.forward(&mut state, VOCAB as u32, 0),
        Err(leleka_gptoss::ModelError::TokenOutOfRange(_))
    ));
}

#[test]
fn chunked_prefill_is_bit_identical_to_feeding_tokens_one_at_a_time() {
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let tokens = [5u32, 17, 3, 42, 9, 60, 11, 30, 2, 71, 8];
    for threads in [1usize, 3] {
        let mut model = Model::load(
            std::sync::Arc::new(w.file.clone()),
            &gguf,
            Dispatch::best(),
            threads,
        )
        .unwrap();
        let mut seq = State::new(&model.config, 16);
        let mut seq_next = 0;
        for (pos, t) in tokens.iter().enumerate() {
            seq_next = model.forward(&mut seq, *t, pos).unwrap();
        }
        // the continuation after the prompt exercises the cache the prefill filled
        let seq_after = model.forward(&mut seq, 13, tokens.len()).unwrap();
        for chunk in [1usize, 2, 3, 4, 11, 64] {
            model.set_prefill_chunk(chunk);
            let mut st = State::new(&model.config, 16);
            let next = model.prefill(&mut st, &tokens, 0).unwrap();
            assert_eq!(next, Some(seq_next), "chunk {chunk} threads {threads}");
            let prefill_logits = st.logits.clone();
            let after = model.forward(&mut st, 13, tokens.len()).unwrap();
            assert_eq!(after, seq_after, "chunk {chunk} threads {threads}");
            assert_eq!(
                st.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                seq.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "logits after the continuation, chunk {chunk} threads {threads}"
            );
            // logits right after the prefill, against a fresh sequential run of the same tokens
            let mut again = State::new(&model.config, 16);
            for (pos, t) in tokens.iter().enumerate() {
                model.forward(&mut again, *t, pos).unwrap();
            }
            assert_eq!(
                prefill_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                again.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "logits after the prefill, chunk {chunk} threads {threads}"
            );
        }
    }
}

#[test]
fn prefill_can_resume_after_an_earlier_prefix() {
    let w = build_world(10);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(
        std::sync::Arc::new(w.file.clone()),
        &gguf,
        Dispatch::best(),
        2,
    )
    .unwrap();
    let tokens = [4u32, 9, 22, 31, 6, 18, 55, 3];
    let mut whole = State::new(&model.config, 16);
    model.prefill(&mut whole, &tokens, 0).unwrap();
    let mut split = State::new(&model.config, 16);
    model.prefill(&mut split, &tokens[..5], 0).unwrap();
    model.prefill(&mut split, &tokens[5..], 5).unwrap();
    assert_eq!(
        whole.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        split.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(model.prefill(&mut whole, &[], 8).unwrap(), None);
}

#[test]
fn prefix_reuse_keeps_the_common_prefix_and_matches_a_fresh_prefill_bit_for_bit() {
    let w = build_world(12);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let mut model = Model::load(
        std::sync::Arc::new(w.file.clone()),
        &gguf,
        Dispatch::best(),
        2,
    )
    .unwrap();
    model.set_prefill_chunk(3);
    let bits = |s: &State| s.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let fresh = |tokens: &[u32]| {
        let mut s = State::new(&model.config, 16);
        let next = model.prefill(&mut s, tokens, 0).unwrap().unwrap();
        (bits(&s), next)
    };
    let first = [4u32, 9, 22, 31, 6, 18];
    let mut st = State::new(&model.config, 16);
    let r = model.prefill_reuse(&mut st, &first).unwrap();
    assert_eq!((r.reused, r.computed), (0, 6));
    // generated tokens are cached too, so the next prompt can extend past the old prompt
    model.forward(&mut st, 13, 6).unwrap();
    assert_eq!(st.cached_tokens(), &[4, 9, 22, 31, 6, 18, 13]);

    // same prompt again: everything but the last token is reused
    let r = model.prefill_reuse(&mut st, &first).unwrap();
    assert_eq!((r.reused, r.computed), (5, 1));
    assert_eq!((bits(&st), r.next), fresh(&first));

    // a longer prompt that extends the old one
    let longer = [4u32, 9, 22, 31, 6, 18, 40, 2, 7];
    let r = model.prefill_reuse(&mut st, &longer).unwrap();
    assert_eq!((r.reused, r.computed), (6, 3));
    assert_eq!((bits(&st), r.next), fresh(&longer));

    // a prompt that diverges in the middle
    let diverging = [4u32, 9, 22, 50, 6, 18, 40];
    let r = model.prefill_reuse(&mut st, &diverging).unwrap();
    assert_eq!((r.reused, r.computed), (3, 4));
    assert_eq!((bits(&st), r.next), fresh(&diverging));

    // a prompt that shares nothing, and one that is a strict prefix of the cache
    let r = model.prefill_reuse(&mut st, &[70, 1]).unwrap();
    assert_eq!((r.reused, r.computed), (0, 2));
    let r = model.prefill_reuse(&mut st, &[70]).unwrap();
    assert_eq!((r.reused, r.computed), (0, 1));
    assert_eq!((bits(&st), r.next), fresh(&[70]));

    assert!(model.prefill_reuse(&mut st, &[]).is_err());
    // feeding a position beyond the cached tokens is refused
    assert!(model.forward(&mut st, 1, 5).is_err());
}

#[test]
fn greedy_generation_is_deterministic_and_respects_stop_tokens() {
    let w = build_world(6);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(
        std::sync::Arc::new(w.file.clone()),
        &gguf,
        Dispatch::best(),
        1,
    )
    .unwrap();
    let mut s1 = State::new(&model.config, 16);
    let out1 = model.generate_greedy(&mut s1, &[1, 2, 3], 6, &[]).unwrap();
    let mut s2 = State::new(&model.config, 16);
    let out2 = model.generate_greedy(&mut s2, &[1, 2, 3], 6, &[]).unwrap();
    assert_eq!(out1, out2);
    assert_eq!(out1.len(), 6);
    let mut s3 = State::new(&model.config, 16);
    let stopped = model
        .generate_greedy(&mut s3, &[1, 2, 3], 6, &[out1[2]])
        .unwrap();
    assert_eq!(stopped, out1[..2].to_vec());
}

#[test]
fn logits_after_each_are_bit_identical_to_feeding_tokens_one_at_a_time() {
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let prefix = [5u32, 17, 3, 42];
    let batch = [9u32, 60, 11, 30, 2];
    for threads in [1usize, 3] {
        let model = Model::load(
            std::sync::Arc::new(w.file.clone()),
            &gguf,
            Dispatch::best(),
            threads,
        )
        .unwrap();
        let mut seq = State::new(&model.config, 16);
        let mut expected = Vec::new();
        for (pos, t) in prefix.iter().chain(&batch).enumerate() {
            model.forward(&mut seq, *t, pos).unwrap();
            if pos >= prefix.len() {
                expected.push(seq.logits.clone());
            }
        }
        let mut st = State::new(&model.config, 16);
        model.prefill(&mut st, &prefix, 0).unwrap();
        let all = model
            .logits_after_each(&mut st, &batch, prefix.len())
            .unwrap();
        assert_eq!(all.len(), batch.len());
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (i, (a, e)) in all.iter().zip(&expected).enumerate() {
            assert_eq!(bits(a), bits(e), "position {i}, threads {threads}");
        }
        assert_eq!(bits(&st.logits), bits(expected.last().unwrap()));
        // dropping the last two and continuing equals the sequential run through them
        st.truncate(prefix.len() + 3);
        model.forward(&mut st, batch[3], prefix.len() + 3).unwrap();
        assert_eq!(bits(&st.logits), bits(&expected[3]));
    }
}

#[test]
fn batches_wider_than_one_kernel_call_are_bit_identical_at_every_level() {
    // 20 tokens: the weight products run as one multi-activation call for 16 activations and one for 4
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let prefix = [5u32, 17];
    let batch: Vec<u32> = (0..20).map(|i| (i * 37 + 11) % VOCAB as u32).collect();
    for isa in leleka_cpu_kernels::Isa::ALL {
        let Ok(dispatch) = Dispatch::with_isa(isa) else {
            continue;
        };
        let model = Model::load(std::sync::Arc::new(w.file.clone()), &gguf, dispatch, 3).unwrap();
        let mut seq = State::new(&model.config, 32);
        let mut expected = Vec::new();
        for (pos, t) in prefix.iter().chain(&batch).enumerate() {
            model.forward(&mut seq, *t, pos).unwrap();
            if pos >= prefix.len() {
                expected.push(seq.logits.clone());
            }
        }
        let mut st = State::new(&model.config, 32);
        model.prefill(&mut st, &prefix, 0).unwrap();
        let all = model
            .logits_after_each(&mut st, &batch, prefix.len())
            .unwrap();
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (i, (a, e)) in all.iter().zip(&expected).enumerate() {
            assert_eq!(bits(a), bits(e), "level {isa}, position {i}");
        }
    }
}

#[test]
fn a_copied_prefix_continues_bit_identically_and_leaves_the_source_alone() {
    let w = build_world(8);
    let gguf = Gguf::read(&w.file[..], w.file.len() as u64).unwrap();
    let model = Model::load(
        std::sync::Arc::new(w.file.clone()),
        &gguf,
        Dispatch::best(),
        2,
    )
    .unwrap();
    let bits = |s: &State| s.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let fresh = |tokens: &[u32]| {
        let mut s = State::new(&model.config, 16);
        let r = model.prefill_reuse(&mut s, tokens).unwrap();
        (bits(&s), r.next)
    };
    // conversation A, with a generated token in its cache
    let a_prompt = [4u32, 9, 22, 31, 6, 18, 40];
    let mut a = State::new(&model.config, 16);
    model.prefill_reuse(&mut a, &a_prompt).unwrap();
    model.forward(&mut a, 13, 7).unwrap();
    let a_tokens = a.cached_tokens().to_vec();

    // conversation B shares the first four tokens, then goes its own way
    let b_prompt = [4u32, 9, 22, 31, 50, 2, 8, 60];
    let mut b = State::new(&model.config, 16);
    b.copy_prefix_from(&a, 4);
    assert_eq!(b.cached_tokens(), &a_tokens[..4]);
    let r = model.prefill_reuse(&mut b, &b_prompt).unwrap();
    assert_eq!((r.reused, r.computed), (4, 4));
    assert_eq!((bits(&b), r.next), fresh(&b_prompt));

    // A is untouched: it still holds everything and continues as if B had never existed
    assert_eq!(a.cached_tokens(), a_tokens);
    let a_next = [4u32, 9, 22, 31, 6, 18, 40, 13, 3, 77];
    let r = model.prefill_reuse(&mut a, &a_next).unwrap();
    assert_eq!((r.reused, r.computed), (8, 2));
    assert_eq!((bits(&a), r.next), fresh(&a_next));

    // copying over a state that already holds something replaces it
    b.copy_prefix_from(&a, 5);
    assert_eq!(b.cached_tokens(), &a.cached_tokens()[..5]);
    let r = model.prefill_reuse(&mut b, &a_next).unwrap();
    assert_eq!((r.reused, r.computed), (5, 5));
    assert_eq!((bits(&b), r.next), fresh(&a_next));
}
