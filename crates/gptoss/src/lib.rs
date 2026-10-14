//! gpt-oss decoder on the Leleka CPU kernels. Correctness first: one token at a time, simple loops,
//! f32 KV cache, row-parallel matrix-vector products. Speed work comes after parity with the oracle.
//!
//! Weights stay in the (memory-mapped) model file as ggml blocks and are read in place; only the small
//! F32 tensors (norms, biases, router, sinks) are copied. Layer structure and constants follow
//! llama.cpp's gpt-oss graph (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d): attention with
//! grouped KV heads, learned sinks, alternating sliding-window and full layers (even layers slide),
//! YaRN RoPE in NeoX pairing, a router with softmax over the selected logits, and experts that use a
//! clamped gated activation, with biases everywhere.

pub mod ops;

use leleka_cpu_kernels::Dispatch;
use leleka_gguf::{Gguf, TensorInfo, TensorType};
use std::fmt;

const BLOCK: usize = 32;
const Q8_0_BYTES: usize = 34;
const MXFP4_BYTES: usize = 17;
/// Activation constants of the experts (llama.cpp's `swiglu_oai` defaults for gpt-oss).
const SWIGLU_ALPHA: f32 = 1.702;
const SWIGLU_LIMIT: f32 = 7.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    Missing(String),
    Invalid(String),
    Unsupported(String),
    ContextFull { position: usize, capacity: usize },
    TokenOutOfRange(u32),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(what) => write!(f, "model file lacks {what}"),
            Self::Invalid(what) => write!(f, "invalid model: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::ContextFull { position, capacity } => {
                write!(
                    f,
                    "position {position} exceeds the context capacity {capacity}"
                )
            }
            Self::TokenOutOfRange(t) => write!(f, "token {t} is outside the vocabulary"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Hyper-parameters read from the GGUF metadata.
#[derive(Clone, Debug)]
pub struct Config {
    pub blocks: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff: usize,
    pub sliding_window: usize,
    pub rms_eps: f32,
    pub yarn: ops::Yarn,
    pub vocab: usize,
    pub context_length: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, ModelError> {
        let arch = g
            .get_str("general.architecture")
            .ok_or_else(|| ModelError::Missing("general.architecture".into()))?;
        if arch != "gpt-oss" {
            return Err(ModelError::Unsupported(format!("architecture {arch:?}")));
        }
        let u = |key: &str| -> Result<usize, ModelError> {
            g.get_u64(&format!("{arch}.{key}"))
                .map(|v| v as usize)
                .ok_or_else(|| ModelError::Missing(format!("{arch}.{key}")))
        };
        let f = |key: &str| -> Result<f32, ModelError> {
            match g.get(&format!("{arch}.{key}")) {
                Some(leleka_gguf::Value::F32(v)) => Ok(*v),
                _ => Err(ModelError::Missing(format!("{arch}.{key}"))),
            }
        };
        if g.get_str(&format!("{arch}.rope.scaling.type")) != Some("yarn") {
            return Err(ModelError::Unsupported(
                "rope scaling other than yarn".into(),
            ));
        }
        let head_dim = u("attention.key_length")?;
        if u("attention.value_length")? != head_dim {
            return Err(ModelError::Unsupported(
                "key and value lengths differ".into(),
            ));
        }
        let vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .ok_or_else(|| ModelError::Missing("token_embd.weight".into()))?;
        Ok(Self {
            blocks: u("block_count")?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff: u("expert_feed_forward_length")?,
            sliding_window: u("attention.sliding_window")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            yarn: ops::Yarn::gpt_oss(
                f("rope.freq_base")?,
                f("rope.scaling.factor")?,
                u("rope.scaling.original_context_length")? as u32,
            ),
            vocab,
            context_length: u("context_length")?,
        })
    }

    fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Even layers use the sliding window; odd layers attend to everything (llama.cpp's pattern 2).
    pub fn is_sliding(&self, layer: usize) -> bool {
        layer.is_multiple_of(2)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Q8_0,
    Mxfp4,
}

/// A row-major quantized matrix viewed in place: `rows` rows of `cols` elements.
#[derive(Clone, Copy)]
pub struct QMatrix<'a> {
    data: &'a [u8],
    rows: usize,
    cols: usize,
    kind: Kind,
}

impl<'a> QMatrix<'a> {
    fn block_bytes(&self) -> usize {
        match self.kind {
            Kind::Q8_0 => Q8_0_BYTES,
            Kind::Mxfp4 => MXFP4_BYTES,
        }
    }

    fn row_bytes(&self) -> usize {
        self.cols / BLOCK * self.block_bytes()
    }

    fn row(&self, r: usize) -> &'a [u8] {
        let n = self.row_bytes();
        &self.data[r * n..(r + 1) * n]
    }

    /// Rows `start..start + count` as a new view (used to slice one expert out of a stacked tensor).
    fn slice_rows(&self, start: usize, count: usize) -> QMatrix<'a> {
        debug_assert!(start + count <= self.rows);
        let n = self.row_bytes();
        QMatrix {
            data: &self.data[start * n..(start + count) * n],
            rows: count,
            cols: self.cols,
            kind: self.kind,
        }
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: QMatrix<'a>,
    wk: QMatrix<'a>,
    wv: QMatrix<'a>,
    wo: QMatrix<'a>,
    bq: Vec<f32>,
    bk: Vec<f32>,
    bv: Vec<f32>,
    bo: Vec<f32>,
    sinks: Vec<f32>,
    post_norm: Vec<f32>,
    router_w: Vec<f32>,
    router_b: Vec<f32>,
    gate: QMatrix<'a>,
    up: QMatrix<'a>,
    down: QMatrix<'a>,
    gate_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
}

/// The loaded model: configuration plus views of the weights.
pub struct Model<'a> {
    pub config: Config,
    embd: QMatrix<'a>,
    output: QMatrix<'a>,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    dispatch: Dispatch,
    threads: usize,
}

fn f32_tensor(file: &[u8], g: &Gguf, name: &str, expect: &[u64]) -> Result<Vec<f32>, ModelError> {
    let t = g
        .tensor(name)
        .ok_or_else(|| ModelError::Missing(name.into()))?;
    if t.tensor_type != TensorType::F32 || t.dims != expect {
        return Err(ModelError::Invalid(format!(
            "{name}: expected F32 {expect:?}, found {:?} {:?}",
            t.tensor_type, t.dims
        )));
    }
    Ok(bytes_of(file, g, t, name)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn bytes_of<'a>(
    file: &'a [u8],
    g: &Gguf,
    t: &TensorInfo,
    name: &str,
) -> Result<&'a [u8], ModelError> {
    let start = usize::try_from(g.absolute_offset(t))
        .map_err(|_| ModelError::Invalid(format!("{name}: offset")))?;
    let end = start
        .checked_add(t.bytes as usize)
        .ok_or_else(|| ModelError::Invalid(format!("{name}: size")))?;
    file.get(start..end)
        .ok_or_else(|| ModelError::Invalid(format!("{name}: lies outside the file bytes")))
}

fn q_tensor<'a>(
    file: &'a [u8],
    g: &Gguf,
    name: &str,
    kind: Kind,
    cols: usize,
    rows: usize,
) -> Result<QMatrix<'a>, ModelError> {
    let t = g
        .tensor(name)
        .ok_or_else(|| ModelError::Missing(name.into()))?;
    let want = match kind {
        Kind::Q8_0 => TensorType::Q8_0,
        Kind::Mxfp4 => TensorType::Mxfp4,
    };
    let total_rows: u64 = t.dims[1..].iter().product();
    if t.tensor_type != want
        || t.dims[0] != cols as u64
        || total_rows != rows as u64
        || !cols.is_multiple_of(BLOCK)
    {
        return Err(ModelError::Invalid(format!(
            "{name}: expected {want:?} with {cols} columns and {rows} rows, found {:?} {:?}",
            t.tensor_type, t.dims
        )));
    }
    Ok(QMatrix {
        data: bytes_of(file, g, t, name)?,
        rows,
        cols,
        kind,
    })
}

impl<'a> Model<'a> {
    /// Build views over `file` (the whole mapped GGUF) using the already validated `gguf` header.
    pub fn load(
        file: &'a [u8],
        g: &Gguf,
        dispatch: Dispatch,
        threads: usize,
    ) -> Result<Self, ModelError> {
        let c = Config::from_gguf(g)?;
        let (e, qw, kw, ff, ne) = (c.n_embd, c.q_width(), c.kv_width(), c.n_ff, c.n_expert);
        let mut layers = Vec::with_capacity(c.blocks);
        for l in 0..c.blocks {
            let n = |s: &str| format!("blk.{l}.{s}");
            layers.push(Layer {
                attn_norm: f32_tensor(file, g, &n("attn_norm.weight"), &[e as u64])?,
                wq: q_tensor(file, g, &n("attn_q.weight"), Kind::Q8_0, e, qw)?,
                wk: q_tensor(file, g, &n("attn_k.weight"), Kind::Q8_0, e, kw)?,
                wv: q_tensor(file, g, &n("attn_v.weight"), Kind::Q8_0, e, kw)?,
                wo: q_tensor(file, g, &n("attn_output.weight"), Kind::Q8_0, qw, e)?,
                bq: f32_tensor(file, g, &n("attn_q.bias"), &[qw as u64])?,
                bk: f32_tensor(file, g, &n("attn_k.bias"), &[kw as u64])?,
                bv: f32_tensor(file, g, &n("attn_v.bias"), &[kw as u64])?,
                bo: f32_tensor(file, g, &n("attn_output.bias"), &[e as u64])?,
                sinks: f32_tensor(file, g, &n("attn_sinks.weight"), &[c.n_head as u64])?,
                post_norm: f32_tensor(file, g, &n("post_attention_norm.weight"), &[e as u64])?,
                router_w: f32_tensor(file, g, &n("ffn_gate_inp.weight"), &[e as u64, ne as u64])?,
                router_b: f32_tensor(file, g, &n("ffn_gate_inp.bias"), &[ne as u64])?,
                gate: q_tensor(file, g, &n("ffn_gate_exps.weight"), Kind::Mxfp4, e, ne * ff)?,
                up: q_tensor(file, g, &n("ffn_up_exps.weight"), Kind::Mxfp4, e, ne * ff)?,
                down: q_tensor(file, g, &n("ffn_down_exps.weight"), Kind::Mxfp4, ff, ne * e)?,
                gate_b: f32_tensor(file, g, &n("ffn_gate_exps.bias"), &[ff as u64, ne as u64])?,
                up_b: f32_tensor(file, g, &n("ffn_up_exps.bias"), &[ff as u64, ne as u64])?,
                down_b: f32_tensor(file, g, &n("ffn_down_exps.bias"), &[e as u64, ne as u64])?,
            });
        }
        Ok(Self {
            embd: q_tensor(file, g, "token_embd.weight", Kind::Q8_0, e, c.vocab)?,
            output: q_tensor(file, g, "output.weight", Kind::Q8_0, e, c.vocab)?,
            output_norm: f32_tensor(file, g, "output_norm.weight", &[e as u64])?,
            layers,
            config: c,
            dispatch,
            threads: threads.max(1),
        })
    }

    pub fn dispatch(&self) -> &Dispatch {
        &self.dispatch
    }
}

/// Mutable per-sequence state: KV cache and scratch buffers.
pub struct State {
    capacity: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Logits of the last forward pass.
    pub logits: Vec<f32>,
}

impl State {
    pub fn new(config: &Config, capacity: usize) -> Self {
        let per_layer = capacity * config.kv_width();
        Self {
            capacity,
            k: vec![vec![0.0; per_layer]; config.blocks],
            v: vec![vec![0.0; per_layer]; config.blocks],
            logits: vec![0.0; config.vocab],
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Dequantize one Q8_0 row into `out`.
fn dequantize_q8_0_row(row: &[u8], out: &mut [f32]) {
    for (block, o) in row
        .as_chunks::<Q8_0_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<BLOCK>().0.iter_mut())
    {
        let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (slot, q) in o.iter_mut().zip(&block[2..]) {
            *slot = f32::from(*q as i8) * d;
        }
    }
}

/// `out[i] = dot(row(rows.start + i), activation) + bias[i]` for each row, in parallel over rows.
fn matvec(
    d: &Dispatch,
    m: &QMatrix<'_>,
    first_row: usize,
    activation: &[u8],
    bias: Option<&[f32]>,
    out: &mut [f32],
    threads: usize,
) -> Result<(), ModelError> {
    let run = |chunk_start: usize, chunk: &mut [f32]| -> Result<(), ModelError> {
        for (i, slot) in chunk.iter_mut().enumerate() {
            let row = m.row(first_row + chunk_start + i);
            let dot = match m.kind {
                Kind::Q8_0 => d.dot_q8_0_q8_0(row, activation),
                Kind::Mxfp4 => d.dot_mxfp4_q8_0(row, activation),
            }
            .map_err(|e| ModelError::Invalid(format!("kernel: {e}")))?;
            *slot = dot + bias.map_or(0.0, |b| b[chunk_start + i]);
        }
        Ok(())
    };
    if threads <= 1 || out.len() < 64 {
        return run(0, out);
    }
    let per = out.len().div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = out
            .chunks_mut(per)
            .enumerate()
            .map(|(i, chunk)| {
                let run = &run;
                s.spawn(move || run(i * per, chunk))
            })
            .collect();
        handles
            .into_iter()
            .try_for_each(|h| h.join().expect("matvec worker panicked"))
    })
}

impl Model<'_> {
    /// Run one token at position `pos`, fill `state.logits` and return the greedy next token.
    pub fn forward(&self, state: &mut State, token: u32, pos: usize) -> Result<u32, ModelError> {
        let c = &self.config;
        if token as usize >= c.vocab {
            return Err(ModelError::TokenOutOfRange(token));
        }
        if pos >= state.capacity {
            return Err(ModelError::ContextFull {
                position: pos,
                capacity: state.capacity,
            });
        }
        let d = &self.dispatch;
        let (e, hd) = (c.n_embd, c.head_dim);
        let (qw, kw) = (c.q_width(), c.kv_width());
        let group = c.n_head / c.n_head_kv;
        let quant = |x: &[f32]| -> Result<Vec<u8>, ModelError> {
            let mut out = vec![0u8; x.len() / BLOCK * Q8_0_BYTES];
            d.quantize_q8_0(x, &mut out)
                .map_err(|e| ModelError::Invalid(format!("quantize: {e}")))?;
            Ok(out)
        };

        let mut x = vec![0.0f32; e];
        dequantize_q8_0_row(self.embd.row(token as usize), &mut x);

        let mut rotation = vec![(0.0f32, 0.0f32); hd / 2];
        c.yarn.rotation(pos as u32, hd, &mut rotation);
        let mut h = vec![0.0f32; e];
        let (mut q, mut k, mut v) = (vec![0.0f32; qw], vec![0.0f32; kw], vec![0.0f32; kw]);
        let mut scores = vec![0.0f32; pos + 1];
        let mut attn = vec![0.0f32; qw];
        let mut proj = vec![0.0f32; e];

        for (l, layer) in self.layers.iter().enumerate() {
            // --- attention ---
            ops::rms_norm(&x, &layer.attn_norm, c.rms_eps, &mut h);
            let hq = quant(&h)?;
            matvec(d, &layer.wq, 0, &hq, Some(&layer.bq), &mut q, self.threads)?;
            matvec(d, &layer.wk, 0, &hq, Some(&layer.bk), &mut k, self.threads)?;
            matvec(d, &layer.wv, 0, &hq, Some(&layer.bv), &mut v, self.threads)?;
            for head in q.chunks_exact_mut(hd) {
                ops::rope_neox(head, &rotation);
            }
            for head in k.chunks_exact_mut(hd) {
                ops::rope_neox(head, &rotation);
            }
            state.k[l][pos * kw..(pos + 1) * kw].copy_from_slice(&k);
            state.v[l][pos * kw..(pos + 1) * kw].copy_from_slice(&v);
            let first = if c.is_sliding(l) {
                (pos + 1).saturating_sub(c.sliding_window)
            } else {
                0
            };
            let (kc, vc) = (&state.k[l], &state.v[l]);
            for (head, out) in attn.chunks_exact_mut(hd).enumerate() {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                ops::attend_with_sink(
                    ops::Head {
                        query: qh,
                        scale: 1.0 / (hd as f32).sqrt(),
                        sink: layer.sinks[head],
                    },
                    |p| &kc[p * kw + kvh * hd..p * kw + (kvh + 1) * hd],
                    |p| &vc[p * kw + kvh * hd..p * kw + (kvh + 1) * hd],
                    first..pos + 1,
                    &mut scores,
                    out,
                );
            }
            let aq = quant(&attn)?;
            matvec(
                d,
                &layer.wo,
                0,
                &aq,
                Some(&layer.bo),
                &mut proj,
                self.threads,
            )?;
            for (xi, p) in x.iter_mut().zip(&proj) {
                *xi += p;
            }

            // --- mixture of experts ---
            ops::rms_norm(&x, &layer.post_norm, c.rms_eps, &mut h);
            let mut logits = vec![0.0f32; c.n_expert];
            for (ex, slot) in logits.iter_mut().enumerate() {
                let w = &layer.router_w[ex * e..(ex + 1) * e];
                let mut dot = 0.0f32;
                for (a, b) in w.iter().zip(&h) {
                    dot += a * b;
                }
                *slot = dot + layer.router_b[ex];
            }
            let chosen = ops::route_top_k(&logits, c.n_expert_used);
            let hq = quant(&h)?;
            let mut moe = vec![0.0f32; e];
            let mut gate = vec![0.0f32; c.n_ff];
            let mut up = vec![0.0f32; c.n_ff];
            let mut act = vec![0.0f32; c.n_ff];
            let mut down = vec![0.0f32; e];
            for (ex, weight) in chosen {
                let b = |all: &'_ [f32], width: usize| -> Vec<f32> {
                    all[ex * width..(ex + 1) * width].to_vec()
                };
                let g = layer.gate.slice_rows(ex * c.n_ff, c.n_ff);
                let u = layer.up.slice_rows(ex * c.n_ff, c.n_ff);
                let dn = layer.down.slice_rows(ex * e, e);
                matvec(
                    d,
                    &g,
                    0,
                    &hq,
                    Some(&b(&layer.gate_b, c.n_ff)),
                    &mut gate,
                    self.threads,
                )?;
                matvec(
                    d,
                    &u,
                    0,
                    &hq,
                    Some(&b(&layer.up_b, c.n_ff)),
                    &mut up,
                    self.threads,
                )?;
                for ((a, gv), uv) in act.iter_mut().zip(&gate).zip(&up) {
                    *a = ops::swiglu_oai(*gv, *uv, SWIGLU_ALPHA, SWIGLU_LIMIT);
                }
                let actq = quant(&act)?;
                matvec(
                    d,
                    &dn,
                    0,
                    &actq,
                    Some(&b(&layer.down_b, e)),
                    &mut down,
                    self.threads,
                )?;
                for (m, dv) in moe.iter_mut().zip(&down) {
                    *m += weight * dv;
                }
            }
            for (xi, m) in x.iter_mut().zip(&moe) {
                *xi += m;
            }
        }

        ops::rms_norm(&x, &self.output_norm, c.rms_eps, &mut h);
        let hq = quant(&h)?;
        matvec(
            d,
            &self.output,
            0,
            &hq,
            None,
            &mut state.logits,
            self.threads,
        )?;
        let mut best = 0usize;
        for (i, l) in state.logits.iter().enumerate() {
            if *l > state.logits[best] {
                best = i;
            }
        }
        Ok(best as u32)
    }

    /// Feed `prompt` and then generate up to `max_new` tokens greedily, stopping early on `stop`.
    pub fn generate_greedy(
        &self,
        state: &mut State,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>, ModelError> {
        let mut next = 0;
        for (pos, token) in prompt.iter().enumerate() {
            next = self.forward(state, *token, pos)?;
        }
        let mut out = Vec::new();
        let mut pos = prompt.len();
        while out.len() < max_new && !prompt.is_empty() {
            if stop.contains(&next) {
                break;
            }
            out.push(next);
            if out.len() == max_new {
                break;
            }
            next = self.forward(state, next, pos)?;
            pos += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversion_covers_normal_subnormal_and_special_values() {
        assert_eq!(half_to_f32(0x3C00), 1.0);
        assert_eq!(half_to_f32(0xC000), -2.0);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(half_to_f32(0x7BFF), 65504.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert!(half_to_f32(0x7C00).is_infinite());
        assert!(half_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn sliding_layers_are_the_even_ones() {
        let c = Config {
            blocks: 4,
            n_embd: 64,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 16,
            n_expert: 4,
            n_expert_used: 2,
            n_ff: 64,
            sliding_window: 4,
            rms_eps: 1e-5,
            yarn: ops::Yarn::gpt_oss(10000.0, 32.0, 4096),
            vocab: 96,
            context_length: 4096,
        };
        assert!(c.is_sliding(0) && !c.is_sliding(1) && c.is_sliding(2));
    }
}
