//! gpt-oss decoder on the Leleka CPU kernels. Decode runs one token at a time and prefill runs chunks of
//! tokens through the same code, so every weight row is read once per chunk. The KV cache is half precision.
//!
//! Weights stay in the (memory-mapped) model file as ggml blocks and are read in place; only the small
//! F32 tensors (norms, biases, router, sinks) are copied. Layer structure and constants follow
//! llama.cpp's gpt-oss graph (MIT, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d): attention with
//! grouped KV heads, learned sinks, alternating sliding-window and full layers (even layers slide),
//! YaRN RoPE in NeoX pairing, a router with softmax over the selected logits, and experts that use a
//! clamped gated activation, with biases everywhere.
//!
//! Parallelism: a persistent pool ([`pool::Pool`]) runs each group of matrix-vector products as one
//! region; participants claim row chunks dynamically, so fast and slow cores share the work. A layer has
//! four regions (QKV, output projection, expert gate+up, expert down) instead of one per product.

pub mod ops;
pub mod pool;
pub mod sampling;
pub mod speculate;

use leleka_cpu_kernels::{Dispatch, MULTI_MAX, Q8rRef};
use leleka_gguf::{Gguf, TensorInfo, TensorType};
use pool::{ChunkCounter, Pool};
use std::fmt;
use std::sync::{Arc, RwLock};

const BLOCK: usize = 32;
const Q8_0_BYTES: usize = 34;
const MXFP4_BYTES: usize = 17;
/// Activation constants of the experts (llama.cpp's `swiglu_oai` defaults for gpt-oss).
pub const SWIGLU_ALPHA: f32 = 1.702;
pub const SWIGLU_LIMIT: f32 = 7.0;
/// Smallest chunk of rows a participant claims at once.
const MIN_CHUNK_ROWS: usize = 16;
/// Tokens per prefill chunk unless changed with [Model::set_prefill_chunk].
const DEFAULT_PREFILL_CHUNK: usize = 64;

/// The bytes of a model file: a memory mapping, or a buffer in tests.
pub trait ModelBytes: Send + Sync + 'static {
    fn bytes(&self) -> &[u8];
}

impl ModelBytes for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

impl ModelBytes for leleka_cpu_sys::mapping::Mapping {
    fn bytes(&self) -> &[u8] {
        self.as_bytes()
    }
}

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

/// EXPERIMENTAL and lossy: `LELEKA_EXPERIMENTAL_EXPERTS_USED=N` routes every token to N experts instead of the
/// model's own count (fewer expert bytes per decoded token). Off unless set; not covered by any quality gate.
fn experimental_experts_used(model_value: usize) -> usize {
    let Some(n) = std::env::var("LELEKA_EXPERIMENTAL_EXPERTS_USED")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (1..model_value).contains(n))
    else {
        return model_value;
    };
    eprintln!(
        "leleka-gptoss: EXPERIMENTAL lossy mode: {n} experts per token instead of {model_value}"
    );
    n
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
            n_expert_used: experimental_experts_used(u("expert_used_count")?),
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

    pub fn q_width(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Even layers use the sliding window; odd layers attend to everything (llama.cpp's pattern 2).
    pub fn is_sliding(&self, layer: usize) -> bool {
        layer.is_multiple_of(2)
    }
}

/// Block format of a weight matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Q8_0,
    Mxfp4,
}

/// A read-only view of a row-major quantized matrix in ggml blocks (`rows` rows of `cols` columns).
#[derive(Clone, Copy, Debug)]
pub struct WeightView<'a> {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

impl<'a> From<&'a QMatrix> for WeightView<'a> {
    fn from(m: &'a QMatrix) -> Self {
        Self {
            kind: m.kind,
            rows: m.rows,
            cols: m.cols,
            data: m.data(),
        }
    }
}

/// Read-only access to the weights of one layer, for prefill accelerators. The expert matrices hold
/// `n_expert * n_ff` (gate, up) or `n_expert * n_embd` (down) rows, expert after expert; their biases are laid
/// out the same way.
pub struct LayerView<'a> {
    pub attn_norm: &'a [f32],
    pub wq: WeightView<'a>,
    pub wk: WeightView<'a>,
    pub wv: WeightView<'a>,
    pub wo: WeightView<'a>,
    pub bq: &'a [f32],
    pub bk: &'a [f32],
    pub bv: &'a [f32],
    pub bo: &'a [f32],
    pub sinks: &'a [f32],
    pub post_norm: &'a [f32],
    pub router_w: &'a [f32],
    pub router_b: &'a [f32],
    pub gate: WeightView<'a>,
    pub up: WeightView<'a>,
    pub down: WeightView<'a>,
    pub gate_b: &'a [f32],
    pub up_b: &'a [f32],
    pub down_b: &'a [f32],
}

/// A row-major quantized matrix viewed in place in the shared model bytes.
#[derive(Clone)]
struct QMatrix {
    bytes: Arc<dyn ModelBytes>,
    offset: usize,
    len: usize,
    rows: usize,
    cols: usize,
    kind: Kind,
}

impl QMatrix {
    fn block_bytes(&self) -> usize {
        match self.kind {
            Kind::Q8_0 => Q8_0_BYTES,
            Kind::Mxfp4 => MXFP4_BYTES,
        }
    }

    fn row_bytes(&self) -> usize {
        self.cols / BLOCK * self.block_bytes()
    }

    fn data(&self) -> &[u8] {
        &self.bytes.bytes()[self.offset..self.offset + self.len]
    }
}

/// A bias vector shared between jobs, with the offset of the slice that belongs to one product.
#[derive(Clone)]
struct Bias {
    data: Arc<Vec<f32>>,
    offset: usize,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: QMatrix,
    wk: QMatrix,
    wv: QMatrix,
    wo: QMatrix,
    bq: Arc<Vec<f32>>,
    bk: Arc<Vec<f32>>,
    bv: Arc<Vec<f32>>,
    bo: Arc<Vec<f32>>,
    sinks: Arc<Vec<f32>>,
    post_norm: Vec<f32>,
    router_w: Vec<f32>,
    router_b: Vec<f32>,
    gate: QMatrix,
    up: QMatrix,
    down: QMatrix,
    gate_b: Arc<Vec<f32>>,
    up_b: Arc<Vec<f32>>,
    down_b: Arc<Vec<f32>>,
}

/// The loaded model: configuration, views of the weights and the thread pool.
pub struct Model {
    pub config: Config,
    embd: QMatrix,
    output: QMatrix,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    dispatch: Dispatch,
    pool: Pool,
    prefill_chunk: usize,
    multi_activation: bool,
}

fn bytes_of(
    file: &dyn ModelBytes,
    g: &Gguf,
    t: &TensorInfo,
    name: &str,
) -> Result<(usize, usize), ModelError> {
    let start = usize::try_from(g.absolute_offset(t))
        .map_err(|_| ModelError::Invalid(format!("{name}: offset")))?;
    let len = t.bytes as usize;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ModelError::Invalid(format!("{name}: size")))?;
    if end > file.bytes().len() {
        return Err(ModelError::Invalid(format!(
            "{name}: lies outside the file bytes"
        )));
    }
    Ok((start, len))
}

fn f32_tensor(
    file: &dyn ModelBytes,
    g: &Gguf,
    name: &str,
    expect: &[u64],
) -> Result<Vec<f32>, ModelError> {
    let t = g
        .tensor(name)
        .ok_or_else(|| ModelError::Missing(name.into()))?;
    if t.tensor_type != TensorType::F32 || t.dims != expect {
        return Err(ModelError::Invalid(format!(
            "{name}: expected F32 {expect:?}, found {:?} {:?}",
            t.tensor_type, t.dims
        )));
    }
    let (start, len) = bytes_of(file, g, t, name)?;
    Ok(file.bytes()[start..start + len]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// EXPERIMENTAL, quality probe only: `LELEKA_EXPERIMENTAL_FAKE_BITS=N` re-rounds the attention and output Q8_0
/// weights to an N-bit symmetric grid per block of 32 (absmax scale in half precision) while keeping them in Q8_0
/// storage, to measure how much quality an N-bit (plus 0.5 bit of scale) format would cost. Gives no speed-up.
fn fake_bits_for(name: &str) -> Option<u32> {
    if !(name.contains("attn_") || name == "output.weight") {
        return None;
    }
    std::env::var("LELEKA_EXPERIMENTAL_FAKE_BITS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|b| (2..8).contains(b))
}

fn f32_to_half_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp >= 31 {
        return sign | 0x7bff;
    }
    if exp <= 0 {
        // half-precision subnormal: shift the mantissa (with its implicit one) into place, rounding to nearest
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut h = m >> shift;
        if (m >> (shift - 1)) & 1 == 1 {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    if mant & 0x1000 != 0 {
        h += 1;
    }
    sign | h as u16
}

fn fake_quantize_q8_0(bytes: &[u8], bits: u32) -> Vec<u8> {
    // two bits give the levels -1, 0, 1; three bits give -3..3, and so on
    let levels = ((1u32 << (bits - 1)) - 1) as f32;
    let mut out = Vec::with_capacity(bytes.len());
    for block in bytes.as_chunks::<Q8_0_BYTES>().0 {
        let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let values: Vec<f32> = block[2..].iter().map(|&q| d * f32::from(q as i8)).collect();
        let max = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let new_d_bits = f32_to_half_bits(max / levels);
        let new_d = half_to_f32(new_d_bits);
        out.extend_from_slice(&new_d_bits.to_le_bytes());
        for v in values {
            let q = if new_d > 0.0 {
                (v / new_d).round().clamp(-levels, levels)
            } else {
                0.0
            };
            out.push(q as i8 as u8);
        }
    }
    out
}
/// EXPERIMENTAL, quality probe only: `LELEKA_EXPERIMENTAL_KAR_LEVELS=N` (1..=8) passes the attention and output Q8_0
/// weights through the real KAR codec (`leleka-kar-codec`: f16 absmax scale per group of 32, then an N-level nested
/// codebook fitted to each tensor) and stores the reconstruction in Q8_0, to measure what an N + 0.5 bits per weight
/// KAR format would cost in quality. Storing in Q8_0 adds at most half an 8-bit step per block. Gives no speed-up.
fn kar_levels_for(name: &str) -> Option<u8> {
    // `LELEKA_EXPERIMENTAL_KAR_TENSORS=a,b`: only the tensors whose name contains one of these (default: all of them)
    let selected = std::env::var("LELEKA_EXPERIMENTAL_KAR_TENSORS").map_or(true, |list| {
        list.split(',')
            .any(|part| !part.is_empty() && name.contains(part))
    });
    if !(name.contains("attn_") || name == "output.weight") || !selected {
        return None;
    }
    std::env::var("LELEKA_EXPERIMENTAL_KAR_LEVELS")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .filter(|l| (1..=8).contains(l))
}

/// Groups of 32 sampled evenly across a tensor to fit its codebook (65,536 values, as the KAR preparer uses).
const KAR_SAMPLE_GROUPS: usize = 2048;

fn kar_roundtrip_q8_0(bytes: &[u8], levels: u8, name: &str) -> Result<Vec<u8>, ModelError> {
    kar_roundtrip(bytes.as_chunks::<Q8_0_BYTES>().0, levels, name, |block| {
        let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        std::array::from_fn(|i| d * f32::from(block[2 + i] as i8))
    })
}

/// EXPERIMENTAL, quality probe only: `LELEKA_EXPERIMENTAL_KAR_EXPERT_LEVELS=N` passes the MXFP4 expert weights of
/// the layers in `LELEKA_EXPERIMENTAL_KAR_EXPERT_LAYERS=a-b` (inclusive; default all, which needs about 21 GB) through
/// the KAR codec as above and stores them in Q8_0 (twice the bytes of MXFP4; the products then take the Q8_0 path).
/// `N = 0` is the control: the same Q8_0 storage without KAR.
fn kar_expert_levels_for(name: &str) -> Option<u8> {
    let layer: usize = name.strip_prefix("blk.")?.split('.').next()?.parse().ok()?;
    if !name.contains("_exps.weight") {
        return None;
    }
    let (first, last) = std::env::var("LELEKA_EXPERIMENTAL_KAR_EXPERT_LAYERS")
        .ok()
        .and_then(|r| {
            let (a, b) = r.split_once('-')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .unwrap_or((0, usize::MAX));
    if !(first..=last).contains(&layer) {
        return None;
    }
    std::env::var("LELEKA_EXPERIMENTAL_KAR_EXPERT_LEVELS")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
        .filter(|l| (0..=8).contains(l))
}

fn kar_roundtrip_mxfp4(bytes: &[u8], levels: u8, name: &str) -> Result<Vec<u8>, ModelError> {
    use leleka_cpu_sys::simd::{KVALUES_MXFP4, e8m0_half};
    kar_roundtrip(bytes.as_chunks::<MXFP4_BYTES>().0, levels, name, |block| {
        let d = e8m0_half(block[0]);
        std::array::from_fn(|i| {
            // ggml order: low nibbles are elements 0..16, high nibbles 16..32
            let byte = block[1 + i % 16];
            let nibble = if i < 16 { byte & 0xF } else { byte >> 4 };
            d * f32::from(KVALUES_MXFP4[usize::from(nibble)])
        })
    })
}

/// Encode and decode `blocks` (32 values each, from `dequantize`) with a `levels`-level KAR codebook fitted to an
/// even sample of them, and store the reconstruction as Q8_0 blocks.
fn kar_roundtrip<const N: usize>(
    blocks: &[[u8; N]],
    levels: u8,
    name: &str,
    dequantize: impl Fn(&[u8; N]) -> [f32; BLOCK],
) -> Result<Vec<u8>, ModelError> {
    use leleka_kar_codec as kar;
    let invalid = |e: String| ModelError::Invalid(format!("{name}: KAR probe: {e}"));
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BYTES);
    if levels == 0 {
        // control: the same Q8_0 storage without KAR
        for block in blocks {
            push_q8_0(&dequantize(block), &mut out);
        }
        return Ok(out);
    }
    let step = (blocks.len() / KAR_SAMPLE_GROUPS).max(1);
    let mut sample = Vec::with_capacity(KAR_SAMPLE_GROUPS * BLOCK);
    let mut normalized = [0.0f32; BLOCK];
    for block in blocks.iter().step_by(step) {
        kar::normalize_group_into(&dequantize(block), &mut normalized).map_err(invalid)?;
        sample.extend_from_slice(&normalized);
    }
    let calibration = kar::fit_topdown(&sample, levels).map_err(invalid)?;
    let book = &calibration.books[usize::from(levels) - 1];
    // encode and decode in bounded chunks: groups are independent
    for chunk in blocks.chunks(1 << 15) {
        let values: Vec<f32> = chunk.iter().flat_map(&dequantize).collect();
        let encoded =
            kar::encode_with_boundaries(&values, BLOCK as u16, &calibration.boundaries, levels)
                .map_err(invalid)?;
        let planes: Vec<&[u32]> = encoded.planes.iter().map(Vec::as_slice).collect();
        let mut decoded = vec![0.0f32; values.len()];
        kar::decode_range(
            &encoded.scales,
            book,
            &planes,
            BLOCK as u16,
            0,
            &mut decoded,
        )
        .map_err(invalid)?;
        for group in decoded.as_chunks::<BLOCK>().0 {
            push_q8_0(group, &mut out);
        }
    }
    Ok(out)
}

fn push_q8_0(group: &[f32; BLOCK], out: &mut Vec<u8>) {
    let max = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d_bits = f32_to_half_bits(max / 127.0);
    let d = half_to_f32(d_bits);
    out.extend_from_slice(&d_bits.to_le_bytes());
    out.extend(group.iter().map(|v| {
        if d > 0.0 {
            (v / d).round().clamp(-127.0, 127.0) as i8 as u8
        } else {
            0
        }
    }));
}

fn q_tensor(
    file: &Arc<dyn ModelBytes>,
    g: &Gguf,
    name: &str,
    kind: Kind,
    cols: usize,
    rows: usize,
) -> Result<QMatrix, ModelError> {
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
    let (offset, len) = bytes_of(file.as_ref(), g, t, name)?;
    if let (Kind::Mxfp4, Some(levels)) = (kind, kar_expert_levels_for(name)) {
        let owned = kar_roundtrip_mxfp4(&file.bytes()[offset..offset + len], levels, name)?;
        eprintln!(
            "leleka-gptoss: EXPERIMENTAL KAR probe: {name} through {levels}-level KAR, stored as Q8_0"
        );
        let len = owned.len();
        return Ok(QMatrix {
            bytes: Arc::new(owned),
            offset: 0,
            len,
            rows,
            cols,
            kind: Kind::Q8_0,
        });
    }
    if let (Kind::Q8_0, Some(levels)) = (kind, kar_levels_for(name)) {
        let owned = kar_roundtrip_q8_0(&file.bytes()[offset..offset + len], levels, name)?;
        eprintln!("leleka-gptoss: EXPERIMENTAL KAR probe: {name} through {levels}-level KAR");
        let len = owned.len();
        return Ok(QMatrix {
            bytes: Arc::new(owned),
            offset: 0,
            len,
            rows,
            cols,
            kind,
        });
    }
    if let (Kind::Q8_0, Some(bits)) = (kind, fake_bits_for(name)) {
        let owned = fake_quantize_q8_0(&file.bytes()[offset..offset + len], bits);
        let len = owned.len();
        return Ok(QMatrix {
            bytes: Arc::new(owned),
            offset: 0,
            len,
            rows,
            cols,
            kind,
        });
    }
    Ok(QMatrix {
        bytes: file.clone(),
        offset,
        len,
        rows,
        cols,
        kind,
    })
}

impl Model {
    /// Build views over `file` (the whole GGUF) using the already validated `gguf` header, with a pool
    /// of `threads` participants.
    pub fn load(
        file: Arc<dyn ModelBytes>,
        g: &Gguf,
        dispatch: Dispatch,
        threads: usize,
    ) -> Result<Self, ModelError> {
        let c = Config::from_gguf(g)?;
        let (e, qw, kw, ff, ne) = (c.n_embd, c.q_width(), c.kv_width(), c.n_ff, c.n_expert);
        let f = file.as_ref();
        let mut layers = Vec::with_capacity(c.blocks);
        for l in 0..c.blocks {
            let n = |s: &str| format!("blk.{l}.{s}");
            layers.push(Layer {
                attn_norm: f32_tensor(f, g, &n("attn_norm.weight"), &[e as u64])?,
                wq: q_tensor(&file, g, &n("attn_q.weight"), Kind::Q8_0, e, qw)?,
                wk: q_tensor(&file, g, &n("attn_k.weight"), Kind::Q8_0, e, kw)?,
                wv: q_tensor(&file, g, &n("attn_v.weight"), Kind::Q8_0, e, kw)?,
                wo: q_tensor(&file, g, &n("attn_output.weight"), Kind::Q8_0, qw, e)?,
                bq: Arc::new(f32_tensor(f, g, &n("attn_q.bias"), &[qw as u64])?),
                bk: Arc::new(f32_tensor(f, g, &n("attn_k.bias"), &[kw as u64])?),
                bv: Arc::new(f32_tensor(f, g, &n("attn_v.bias"), &[kw as u64])?),
                bo: Arc::new(f32_tensor(f, g, &n("attn_output.bias"), &[e as u64])?),
                sinks: Arc::new(f32_tensor(
                    f,
                    g,
                    &n("attn_sinks.weight"),
                    &[c.n_head as u64],
                )?),
                post_norm: f32_tensor(f, g, &n("post_attention_norm.weight"), &[e as u64])?,
                router_w: f32_tensor(f, g, &n("ffn_gate_inp.weight"), &[e as u64, ne as u64])?,
                router_b: f32_tensor(f, g, &n("ffn_gate_inp.bias"), &[ne as u64])?,
                gate: q_tensor(
                    &file,
                    g,
                    &n("ffn_gate_exps.weight"),
                    Kind::Mxfp4,
                    e,
                    ne * ff,
                )?,
                up: q_tensor(&file, g, &n("ffn_up_exps.weight"), Kind::Mxfp4, e, ne * ff)?,
                down: q_tensor(
                    &file,
                    g,
                    &n("ffn_down_exps.weight"),
                    Kind::Mxfp4,
                    ff,
                    ne * e,
                )?,
                gate_b: Arc::new(f32_tensor(
                    f,
                    g,
                    &n("ffn_gate_exps.bias"),
                    &[ff as u64, ne as u64],
                )?),
                up_b: Arc::new(f32_tensor(
                    f,
                    g,
                    &n("ffn_up_exps.bias"),
                    &[ff as u64, ne as u64],
                )?),
                down_b: Arc::new(f32_tensor(
                    f,
                    g,
                    &n("ffn_down_exps.bias"),
                    &[e as u64, ne as u64],
                )?),
            });
        }
        Ok(Self {
            embd: q_tensor(&file, g, "token_embd.weight", Kind::Q8_0, e, c.vocab)?,
            output: q_tensor(&file, g, "output.weight", Kind::Q8_0, e, c.vocab)?,
            output_norm: f32_tensor(f, g, "output_norm.weight", &[e as u64])?,
            layers,
            config: c,
            dispatch,
            pool: Pool::new(threads),
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            multi_activation: true,
        })
    }

    pub fn dispatch(&self) -> &Dispatch {
        &self.dispatch
    }

    /// The weights of layer `l`, for prefill accelerators.
    pub fn layer_view(&self, l: usize) -> LayerView<'_> {
        let layer = &self.layers[l];
        LayerView {
            attn_norm: &layer.attn_norm,
            wq: (&layer.wq).into(),
            wk: (&layer.wk).into(),
            wv: (&layer.wv).into(),
            wo: (&layer.wo).into(),
            bq: &layer.bq,
            bk: &layer.bk,
            bv: &layer.bv,
            bo: &layer.bo,
            sinks: &layer.sinks,
            post_norm: &layer.post_norm,
            router_w: &layer.router_w,
            router_b: &layer.router_b,
            gate: (&layer.gate).into(),
            up: (&layer.up).into(),
            down: (&layer.down).into(),
            gate_b: &layer.gate_b,
            up_b: &layer.up_b,
            down_b: &layer.down_b,
        }
    }

    /// Dequantize the embedding of `token` into `out` (`n_embd` floats).
    pub fn embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
        if token as usize >= self.config.vocab || out.len() != self.config.n_embd {
            return Err(ModelError::TokenOutOfRange(token));
        }
        let row_bytes = self.embd.row_bytes();
        dequantize_q8_0_row(
            &self.embd.data()[token as usize * row_bytes..(token as usize + 1) * row_bytes],
            out,
        );
        Ok(())
    }

    /// Final norm, output projection and greedy choice from the hidden state of the last token: fills
    /// `state.logits` and returns the greedy token. Shared by the CPU forward pass and accelerators.
    pub fn next_from_hidden(&self, state: &mut State, hidden: &[f32]) -> Result<u32, ModelError> {
        if hidden.len() != self.config.n_embd {
            return Err(ModelError::Invalid(format!(
                "hidden state of {} values",
                hidden.len()
            )));
        }
        let mut h = vec![0.0f32; hidden.len()];
        ops::rms_norm(hidden, &self.output_norm, self.config.rms_eps, &mut h);
        let hq = self.quantize(&h)?;
        state.logits = self
            .run_region(vec![MatvecJob {
                matrix: self.output.clone(),
                first_row: 0,
                rows: self.config.vocab,
                acts: vec![hq],
                bias: None,
            }])?
            .remove(0);
        Ok(argmax(&state.logits) as u32)
    }

    pub fn threads(&self) -> usize {
        self.pool.participants()
    }
}

/// Wall time spent in each phase of the forward pass, summed over tokens (diagnostics only).
/// Region phases include the wait for the slowest participant, so they measure what the thread
/// pool delivers, not what one core does.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub tokens: u32,
    pub qkv_region: std::time::Duration,
    pub attention: std::time::Duration,
    pub o_region: std::time::Duration,
    pub router: std::time::Duration,
    pub gateup_region: std::time::Duration,
    pub activation: std::time::Duration,
    pub down_region: std::time::Duration,
    pub lm_head: std::time::Duration,
    /// Expert weight sets (gate, up and down of one expert) read, summed over layers and passes.
    pub experts_read: u64,
}

impl Profile {
    /// Milliseconds per token for each phase, one line.
    pub fn report(&self) -> String {
        let n = f64::from(self.tokens.max(1));
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0 / n;
        let total = ms(self.qkv_region)
            + ms(self.attention)
            + ms(self.o_region)
            + ms(self.router)
            + ms(self.gateup_region)
            + ms(self.activation)
            + ms(self.down_region)
            + ms(self.lm_head);
        format!(
            "per token ms: qkv {:.1} | attention {:.1} | o-proj {:.1} | router {:.1} | gate+up {:.1} | activation {:.1} | down {:.1} | lm-head {:.1} | total {:.1}",
            ms(self.qkv_region),
            ms(self.attention),
            ms(self.o_region),
            ms(self.router),
            ms(self.gateup_region),
            ms(self.activation),
            ms(self.down_region),
            ms(self.lm_head),
            total
        )
    }
}

/// Mutable per-sequence state: KV cache and scratch buffers. The cache of each layer sits behind a
/// read-write lock so the attention region can read it from pool threads; writes happen between regions.
pub struct State {
    capacity: usize,
    k: Vec<Arc<RwLock<Vec<u16>>>>,
    v: Vec<Arc<RwLock<Vec<u16>>>>,
    /// The tokens whose keys and values are in the cache, at positions `0..tokens.len()`.
    tokens: Vec<u32>,
    /// Logits of the last forward pass.
    pub logits: Vec<f32>,
    /// Phase timings accumulated over all tokens run with this state.
    pub profile: Profile,
}

impl State {
    pub fn new(config: &Config, capacity: usize) -> Self {
        let per_layer = capacity * config.kv_width();
        let cache = || -> Vec<_> {
            (0..config.blocks)
                .map(|_| Arc::new(RwLock::new(vec![0u16; per_layer])))
                .collect()
        };
        Self {
            capacity,
            k: cache(),
            v: cache(),
            tokens: Vec::new(),
            logits: vec![0.0; config.vocab],
            profile: Profile::default(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The tokens the cache currently holds, in position order.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Copy the keys and values of `layer` at positions `from..to` (half precision, `[position][kv_width]`).
    pub fn kv_rows(&self, layer: usize, from: usize, to: usize) -> (Vec<u16>, Vec<u16>) {
        let width = self.k[layer].read().expect("KV cache lock").len() / self.capacity;
        let k = self.k[layer].read().expect("KV cache lock");
        let v = self.v[layer].read().expect("KV cache lock");
        (
            k[from * width..to * width].to_vec(),
            v[from * width..to * width].to_vec(),
        )
    }

    /// Store keys and values (`[position][kv_width]` halves) of `layer` for positions `pos0..`. The cached
    /// token list is not changed: call [`State::set_cached_tokens`] once all layers are in.
    pub fn store_kv(&mut self, layer: usize, pos0: usize, keys: &[u16], values: &[u16]) {
        LayerCache::store(self, layer, pos0, keys, values);
    }

    /// Record that the cache holds exactly `tokens` (their keys and values were stored by the caller).
    pub fn set_cached_tokens(&mut self, tokens: &[u32]) {
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
    }

    /// Forget every cached position at or after len (the cache contents are overwritten when the
    /// positions are fed again).
    pub fn truncate(&mut self, len: usize) {
        self.tokens.truncate(len);
    }

    /// Make this state hold the first `len` cached tokens of `other` with their keys and values, so a prompt that
    /// starts with them can continue from here while `other` keeps everything it had. Both states must come from
    /// the same model and have the same capacity. The copy costs about 49 KB per token for gpt-oss-20b.
    ///
    /// # Panics
    /// If the capacities differ or `other` holds fewer than `len` tokens.
    pub fn copy_prefix_from(&mut self, other: &State, len: usize) {
        assert_eq!(
            self.capacity, other.capacity,
            "states of different capacity"
        );
        assert!(len <= other.tokens.len(), "copying more tokens than cached");
        for (mine, theirs) in self
            .k
            .iter()
            .zip(&other.k)
            .chain(self.v.iter().zip(&other.v))
        {
            let source = theirs.read().expect("KV cache lock");
            let width = source.len() / self.capacity;
            mine.write().expect("KV cache lock")[..len * width]
                .copy_from_slice(&source[..len * width]);
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&other.tokens[..len]);
    }
}

/// The key and value cache as a layer-by-layer prefill on other hardware sees it: it reads the rows before its
/// tokens one layer at a time and stores its own rows when a layer is done. [`State`] is one; a prefill split
/// between two devices gives the second a cache that waits until the first has stored the layer it needs.
pub trait LayerCache: Sync {
    fn capacity(&self) -> usize;
    /// Keys and values of `layer` at positions `0..to` (`[position][kv_width]` halves).
    fn prefix(&self, layer: usize, to: usize) -> Result<(Vec<u16>, Vec<u16>), ModelError>;
    /// Store keys and values of `layer` for positions `pos0..` (as [`State::store_kv`]).
    fn store(&self, layer: usize, pos0: usize, keys: &[u16], values: &[u16]);
}

impl LayerCache for State {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn prefix(&self, layer: usize, to: usize) -> Result<(Vec<u16>, Vec<u16>), ModelError> {
        Ok(self.kv_rows(layer, 0, to))
    }

    fn store(&self, layer: usize, pos0: usize, keys: &[u16], values: &[u16]) {
        let mut k = self.k[layer].write().expect("KV cache lock");
        let width = k.len() / self.capacity;
        debug_assert!(keys.len() == values.len() && keys.len().is_multiple_of(width));
        k[pos0 * width..pos0 * width + keys.len()].copy_from_slice(keys);
        self.v[layer].write().expect("KV cache lock")[pos0 * width..pos0 * width + values.len()]
            .copy_from_slice(values);
    }
}

/// A prefill that runs on other hardware (the integrated GPU). It runs `tokens` at positions `pos0..`
/// through all layers, stores their keys and values into `state` (it must not change the cached token list),
/// and returns the hidden state of the last token, or `None` when `progress` (given the finished fraction
/// of the work, in 0..=1) asked to stop.
pub trait PrefillAccelerator {
    fn prefill(
        &mut self,
        model: &Model,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
        progress: &mut dyn FnMut(f64) -> bool,
    ) -> Result<Option<Vec<f32>>, ModelError>;

    /// Whether a prefill of `tokens` tokens can start now (enough free memory, say). When it cannot, this
    /// request takes the CPU path and the accelerator stays in use for later ones.
    fn admit(&mut self, _model: &Model, _tokens: usize) -> bool {
        true
    }
}

/// What [`Model::prefill_reuse`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reuse {
    /// Leading prompt tokens whose cached keys and values were kept.
    pub reused: usize,
    /// Prompt tokens that were run through the model.
    pub computed: usize,
    /// Greedy token after the prompt.
    pub next: u32,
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

/// A quantized activation row in both layouts the kernels use: ggml Q8_0 blocks (for Q8_0 weights) and
/// the "q8r" layout, f32 scales converted once plus contiguous int8 quants (for the MXFP4 experts).
struct Act {
    blocks: Vec<u8>,
    scales: Vec<f32>,
    quants: Vec<i8>,
}

/// One product inside a region: `rows` rows starting at `first_row` of `matrix`, each against every
/// quantized activation in `acts` (one for a decoded token, one per token for a prefill chunk), plus an
/// optional bias slice. The output is laid out `[row][activation]`.
struct MatvecJob {
    matrix: QMatrix,
    first_row: usize,
    rows: usize,
    acts: Vec<Arc<Act>>,
    bias: Option<Bias>,
}

/// A contiguous range of rows of one job, claimed by one participant at a time.
struct Chunk {
    job: usize,
    start: usize,
    rows: usize,
}

type ChunkResults = Result<Vec<(usize, Vec<f32>)>, ModelError>;

/// What one participant of the attention region returns: `(token, KV head, outputs of its query heads)`.
type AttentionParts = Result<Vec<(usize, usize, Vec<f32>)>, ModelError>;

/// Greedy choice: the first index holding the largest value.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, l) in values.iter().enumerate() {
        if *l > values[best] {
            best = i;
        }
    }
    best
}

impl Model {
    /// Run a group of products as ONE parallel region. Participants claim row chunks from a shared
    /// counter, so the region ends when the slowest chunk ends rather than the slowest thread's share.
    /// Each weight row is read once and used against every activation of its job.
    fn run_region(&self, jobs: Vec<MatvecJob>) -> Result<Vec<Vec<f32>>, ModelError> {
        let total: usize = jobs.iter().map(|j| j.rows).sum();
        let target_chunks = (self.pool.participants() * 6).max(1);
        let chunk_rows = (total / target_chunks).max(MIN_CHUNK_ROWS);
        let mut chunks = Vec::new();
        for (ji, job) in jobs.iter().enumerate() {
            let mut start = 0;
            while start < job.rows {
                let rows = chunk_rows.min(job.rows - start);
                chunks.push(Chunk {
                    job: ji,
                    start,
                    rows,
                });
                start += rows;
            }
        }
        let jobs = Arc::new(jobs);
        let chunks = Arc::new(chunks);
        let counter = ChunkCounter::new(chunks.len());
        let (dispatch, multi) = (self.dispatch, self.multi_activation);
        let (jobs_in, chunks_in) = (jobs.clone(), chunks.clone());
        let parts: Vec<ChunkResults> = self.pool.broadcast(move |_| {
            let mut done = Vec::new();
            while let Some(ci) = counter.claim() {
                let chunk = &chunks_in[ci];
                let job = &jobs_in[chunk.job];
                let data = job.matrix.data();
                let row_bytes = job.matrix.row_bytes();
                let width = job.acts.len();
                // with several activations the row is decoded once for up to MULTI_MAX of them; every
                // value is bit for bit the one-activation kernel's
                let refs: Vec<Q8rRef> = if multi && width > 1 {
                    job.acts
                        .iter()
                        .map(|a| Q8rRef {
                            scales: &a.scales,
                            quants: &a.quants,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let kernel_error = |e| ModelError::Invalid(format!("kernel: {e}"));
                let mut out = vec![0.0f32; chunk.rows * width];
                for (r, values) in out.chunks_exact_mut(width).enumerate() {
                    let row_index = job.first_row + chunk.start + r;
                    let row = &data[row_index * row_bytes..(row_index + 1) * row_bytes];
                    let bias = job
                        .bias
                        .as_ref()
                        .map_or(0.0, |b| b.data[b.offset + chunk.start + r]);
                    if width == 1 || !multi {
                        for (act, slot) in job.acts.iter().zip(values.iter_mut()) {
                            *slot = match job.matrix.kind {
                                Kind::Q8_0 => dispatch.dot_q8_0_q8_0(row, &act.blocks),
                                Kind::Mxfp4 => {
                                    dispatch.dot_mxfp4_q8r(row, &act.scales, &act.quants)
                                }
                            }
                            .map_err(kernel_error)?;
                        }
                    } else {
                        for (group, slots) in
                            refs.chunks(MULTI_MAX).zip(values.chunks_mut(MULTI_MAX))
                        {
                            match job.matrix.kind {
                                Kind::Q8_0 => dispatch.dot_q8_0_q8r_multi(row, group, slots),
                                Kind::Mxfp4 => dispatch.dot_mxfp4_q8r_multi(row, group, slots),
                            }
                            .map_err(kernel_error)?;
                        }
                    }
                    for v in values.iter_mut() {
                        *v += bias;
                    }
                }
                done.push((ci, out));
            }
            Ok(done)
        });
        let mut outputs: Vec<Vec<f32>> = jobs
            .iter()
            .map(|j| vec![0.0; j.rows * j.acts.len()])
            .collect();
        for part in parts {
            for (ci, values) in part? {
                let chunk = &chunks[ci];
                let width = jobs[chunk.job].acts.len();
                outputs[chunk.job][chunk.start * width..(chunk.start + chunk.rows) * width]
                    .copy_from_slice(&values);
            }
        }
        Ok(outputs)
    }

    fn quantize(&self, x: &[f32]) -> Result<Arc<Act>, ModelError> {
        let mut blocks = vec![0u8; x.len() / BLOCK * Q8_0_BYTES];
        self.dispatch
            .quantize_q8_0(x, &mut blocks)
            .map_err(|e| ModelError::Invalid(format!("quantize: {e}")))?;
        let mut scales = Vec::with_capacity(x.len() / BLOCK);
        let mut quants = Vec::with_capacity(x.len());
        for block in blocks.as_chunks::<Q8_0_BYTES>().0 {
            scales.push(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
            quants.extend(block[2..].iter().map(|q| *q as i8));
        }
        Ok(Arc::new(Act {
            blocks,
            scales,
            quants,
        }))
    }

    /// Run one token at position `pos`, fill `state.logits` and return the greedy next token.
    pub fn forward(&self, state: &mut State, token: u32, pos: usize) -> Result<u32, ModelError> {
        Ok(self
            .forward_chunk(state, &[token], pos, true)?
            .expect("logits were requested"))
    }

    /// Feed `tokens` at positions `pos0..` in chunks of [`Model::prefill_chunk`] tokens, so every weight
    /// row is read once per chunk instead of once per token. The results (KV cache, logits) are bit for
    /// bit what feeding the tokens one at a time gives. Returns the greedy token after the last one.
    pub fn prefill(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Option<u32>, ModelError> {
        let mut next = None;
        let mut done = 0;
        while done < tokens.len() {
            let end = (done + self.prefill_chunk).min(tokens.len());
            next =
                self.forward_chunk(state, &tokens[done..end], pos0 + done, end == tokens.len())?;
            done = end;
        }
        Ok(next)
    }

    /// Run `prompt` through the model, keeping the cached keys and values of the longest common prefix
    /// with what `state` already holds (the previous prompt and its generated tokens). The last prompt
    /// token is always recomputed, because its logits are needed. The result is bit for bit what a fresh
    /// state gives for the same prompt.
    pub fn prefill_reuse(&self, state: &mut State, prompt: &[u32]) -> Result<Reuse, ModelError> {
        Ok(self
            .prefill_reuse_with(state, prompt, &mut |_, _| true)?
            .expect("the progress callback never cancels"))
    }

    /// As [`Model::prefill_reuse`], calling `progress(done, total)` after every chunk (`done` counts the
    /// reused tokens too). If it returns `false` the prefill stops and `None` is returned; the cache then
    /// holds the tokens processed so far.
    pub fn prefill_reuse_with(
        &self,
        state: &mut State,
        prompt: &[u32],
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Option<Reuse>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Invalid("empty prompt".into()));
        }
        let common = state
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let reused = common.min(prompt.len() - 1);
        state.truncate(reused);
        let mut next = None;
        let mut done = reused;
        while done < prompt.len() {
            let end = (done + self.prefill_chunk).min(prompt.len());
            next = self.forward_chunk(state, &prompt[done..end], done, end == prompt.len())?;
            done = end;
            if !progress(done, prompt.len()) {
                return Ok(None);
            }
        }
        Ok(Some(Reuse {
            reused,
            computed: prompt.len() - reused,
            next: next.expect("the last chunk produces logits"),
        }))
    }

    /// As [`Model::prefill_reuse_with`] with the long middle part run by `accelerator` when at least
    /// `min_tokens` prompt tokens need computing; shorter prompts take the CPU path. The accelerator
    /// returns the hidden state of the last token after storing every layer's keys and values; the output
    /// projection and the greedy choice run here ([`Model::next_from_hidden`]). `progress` receives the
    /// number of prompt tokens finished (reused ones included) and the total.
    pub fn prefill_reuse_accelerated(
        &self,
        state: &mut State,
        prompt: &[u32],
        accelerator: &mut dyn PrefillAccelerator,
        min_tokens: usize,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Option<Reuse>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Invalid("empty prompt".into()));
        }
        let common = state
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let reused = common.min(prompt.len() - 1);
        if prompt.len() - reused < min_tokens || !accelerator.admit(self, prompt.len() - reused) {
            return self.prefill_reuse_with(state, prompt, progress);
        }
        state.truncate(reused);
        let total = prompt.len();
        let hidden =
            accelerator.prefill(self, state, &prompt[reused..], reused, &mut |fraction| {
                progress(
                    reused + ((total - reused) as f64 * fraction) as usize,
                    total,
                )
            })?;
        let Some(hidden) = hidden else {
            return Ok(None);
        };
        state.set_cached_tokens(prompt);
        let next = self.next_from_hidden(state, &hidden)?;
        Ok(Some(Reuse {
            reused,
            computed: total - reused,
            next,
        }))
    }

    /// Tokens per prefill chunk.
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    pub fn set_prefill_chunk(&mut self, tokens: usize) {
        self.prefill_chunk = tokens.max(1);
    }

    /// Whether weight products over several tokens decode each weight row once for up to [`MULTI_MAX`] tokens
    /// (the default) or run the one-token kernel per token. Both give the same values bit for bit; the switch
    /// exists for paired speed measurements (`examples/batch_cost.rs`).
    pub fn set_multi_activation(&mut self, on: bool) {
        self.multi_activation = on;
    }

    /// Run `tokens` (positions `pos0..`) through all layers as one batch and return the final hidden state of
    /// every token (empty for no tokens). The tokens are appended to the cached ones.
    #[allow(unused_assignments)] // the last `lap!` resets a timer nobody reads
    fn forward_hidden(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let c = &self.config;
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= c.vocab) {
            return Err(ModelError::TokenOutOfRange(*bad));
        }
        if pos0 + n > state.capacity {
            return Err(ModelError::ContextFull {
                position: pos0 + n - 1,
                capacity: state.capacity,
            });
        }
        if pos0 > state.tokens.len() {
            return Err(ModelError::Invalid(format!(
                "position {pos0} leaves a gap after the {} cached tokens",
                state.tokens.len()
            )));
        }
        let (e, hd) = (c.n_embd, c.head_dim);
        let (qw, kw) = (c.q_width(), c.kv_width());
        let group = c.n_head / c.n_head_kv;

        let row_bytes = self.embd.row_bytes();
        let mut xs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|token| {
                let mut x = vec![0.0f32; e];
                dequantize_q8_0_row(
                    &self.embd.data()
                        [*token as usize * row_bytes..(*token as usize + 1) * row_bytes],
                    &mut x,
                );
                x
            })
            .collect();
        let rotations: Vec<Vec<(f32, f32)>> = (0..n)
            .map(|t| {
                let mut r = vec![(0.0f32, 0.0f32); hd / 2];
                c.yarn.rotation((pos0 + t) as u32, hd, &mut r);
                r
            })
            .collect();
        let mut h = vec![0.0f32; e];
        let mut lap_start = std::time::Instant::now();
        macro_rules! lap {
            ($field:ident) => {
                state.profile.$field += lap_start.elapsed();
                lap_start = std::time::Instant::now();
            };
        }

        for (l, layer) in self.layers.iter().enumerate() {
            // --- attention: region 1 computes Q, K and V of every token together ---
            let mut hqs = Vec::with_capacity(n);
            for x in &xs {
                ops::rms_norm(x, &layer.attn_norm, c.rms_eps, &mut h);
                hqs.push(self.quantize(&h)?);
            }
            let job = |m: &QMatrix, bias: &Arc<Vec<f32>>| MatvecJob {
                matrix: m.clone(),
                first_row: 0,
                rows: m.rows,
                acts: hqs.clone(),
                bias: Some(Bias {
                    data: bias.clone(),
                    offset: 0,
                }),
            };
            let mut qkv = self
                .run_region(vec![
                    job(&layer.wq, &layer.bq),
                    job(&layer.wk, &layer.bk),
                    job(&layer.wv, &layer.bv),
                ])?
                .into_iter();
            let (q_out, k_out, v_out) = (
                qkv.next().unwrap(),
                qkv.next().unwrap(),
                qkv.next().unwrap(),
            );
            lap!(qkv_region);
            let mut qs = vec![0.0f32; n * qw];
            {
                let mut kc = state.k[l].write().expect("KV cache lock");
                let mut vc = state.v[l].write().expect("KV cache lock");
                for t in 0..n {
                    let q_t = &mut qs[t * qw..(t + 1) * qw];
                    for (r, slot) in q_t.iter_mut().enumerate() {
                        *slot = q_out[r * n + t];
                    }
                    for head in q_t.chunks_exact_mut(hd) {
                        ops::rope_neox(head, &rotations[t]);
                    }
                    let p = pos0 + t;
                    let mut k_t: Vec<f32> = (0..kw).map(|r| k_out[r * n + t]).collect();
                    let v_t: Vec<f32> = (0..kw).map(|r| v_out[r * n + t]).collect();
                    for head in k_t.chunks_exact_mut(hd) {
                        ops::rope_neox(head, &rotations[t]);
                    }
                    // the cache holds half precision, as llama.cpp's default does
                    self.dispatch
                        .f32_to_f16(&k_t, &mut kc[p * kw..(p + 1) * kw])
                        .map_err(|e| ModelError::Invalid(format!("cache conversion: {e}")))?;
                    self.dispatch
                        .f32_to_f16(&v_t, &mut vc[p * kw..(p + 1) * kw])
                        .map_err(|e| ModelError::Invalid(format!("cache conversion: {e}")))?;
                }
            }
            // region 2: attention, one work item per (token, KV head); the query heads that share a KV
            // head are computed together
            let qs = Arc::new(qs);
            let (kc, vc) = (state.k[l].clone(), state.v[l].clone());
            let sinks = layer.sinks.clone();
            let counter = ChunkCounter::new(n * c.n_head_kv);
            let (n_head_kv, window, sliding) = (c.n_head_kv, c.sliding_window, c.is_sliding(l));
            let dispatch = self.dispatch;
            let parts: Vec<AttentionParts> = self.pool.broadcast(move |_| {
                let kc = kc.read().expect("KV cache lock");
                let vc = vc.read().expect("KV cache lock");
                let mut done = Vec::new();
                let mut scores = Vec::new();
                while let Some(item) = counter.claim() {
                    let (t, kvh) = (item / n_head_kv, item % n_head_kv);
                    let pos = pos0 + t;
                    let first = if sliding {
                        (pos + 1).saturating_sub(window)
                    } else {
                        0
                    };
                    let attended = pos + 1 - first;
                    scores.resize(group * attended, 0.0f32);
                    let mut out = vec![0.0f32; group * hd];
                    let start = first * kw + kvh * hd;
                    // the query heads kvh * group .. (kvh + 1) * group are adjacent in `qs`
                    let query_start = t * qw + kvh * group * hd;
                    ops::attend_group_with_sink(
                        ops::Group {
                            queries: &qs[query_start..query_start + group * hd],
                            sinks: &sinks[kvh * group..(kvh + 1) * group],
                            scale: 1.0 / (hd as f32).sqrt(),
                        },
                        ops::KvRows {
                            keys: &kc[start..],
                            values: &vc[start..],
                            stride: kw,
                        },
                        attended,
                        &dispatch,
                        &mut scores,
                        &mut out,
                    )
                    .map_err(|e| ModelError::Invalid(format!("attention kernel: {e}")))?;
                    done.push((t, kvh, out));
                }
                Ok(done)
            });
            let mut attns = vec![vec![0.0f32; qw]; n];
            for part in parts {
                for (t, kvh, out) in part? {
                    attns[t][kvh * group * hd..(kvh + 1) * group * hd].copy_from_slice(&out);
                }
            }
            lap!(attention);
            let aqs = attns
                .iter()
                .map(|a| self.quantize(a))
                .collect::<Result<Vec<_>, _>>()?;
            let proj = self
                .run_region(vec![MatvecJob {
                    matrix: layer.wo.clone(),
                    first_row: 0,
                    rows: e,
                    acts: aqs,
                    bias: Some(Bias {
                        data: layer.bo.clone(),
                        offset: 0,
                    }),
                }])?
                .remove(0);
            for (t, x) in xs.iter_mut().enumerate() {
                for (r, xi) in x.iter_mut().enumerate() {
                    *xi += proj[r * n + t];
                }
            }

            lap!(o_region);
            // --- mixture of experts: tokens are grouped by expert so each expert is read once ---
            let mut hqs = Vec::with_capacity(n);
            let mut chosen: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
            for x in &xs {
                ops::rms_norm(x, &layer.post_norm, c.rms_eps, &mut h);
                let mut logits = vec![0.0f32; c.n_expert];
                self.dispatch
                    .rows_dot(&h, &layer.router_w, e, c.n_expert, &mut logits)
                    .map_err(|err| ModelError::Invalid(format!("router kernel: {err}")))?;
                for (slot, bias) in logits.iter_mut().zip(&layer.router_b) {
                    *slot += bias;
                }
                chosen.push(ops::route_top_k(&logits, c.n_expert_used));
                hqs.push(self.quantize(&h)?);
            }
            // (token, slot) pairs routed to each expert, and each pair's index within its expert
            let mut per_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c.n_expert];
            let mut index_in_expert = vec![vec![0usize; c.n_expert_used]; n];
            for (t, picks) in chosen.iter().enumerate() {
                for (slot, (ex, _)) in picks.iter().enumerate() {
                    index_in_expert[t][slot] = per_expert[*ex].len();
                    per_expert[*ex].push((t, slot));
                }
            }
            let active: Vec<usize> = (0..c.n_expert)
                .filter(|ex| !per_expert[*ex].is_empty())
                .collect();
            state.profile.experts_read += active.len() as u64;
            // region 3: gate and up of every active expert, for the tokens routed to it
            let mut jobs = Vec::new();
            for ex in &active {
                let acts: Vec<Arc<Act>> = per_expert[*ex]
                    .iter()
                    .map(|(t, _)| hqs[*t].clone())
                    .collect();
                for (m, b) in [(&layer.gate, &layer.gate_b), (&layer.up, &layer.up_b)] {
                    jobs.push(MatvecJob {
                        matrix: m.clone(),
                        first_row: ex * c.n_ff,
                        rows: c.n_ff,
                        acts: acts.clone(),
                        bias: Some(Bias {
                            data: b.clone(),
                            offset: ex * c.n_ff,
                        }),
                    });
                }
            }
            lap!(router);
            let gu = self.run_region(jobs)?;
            lap!(gateup_region);
            // activation per (expert, token), then region 4: all down projections
            let mut down_jobs = Vec::new();
            for (i, ex) in active.iter().enumerate() {
                let (gate, up) = (&gu[2 * i], &gu[2 * i + 1]);
                let na = per_expert[*ex].len();
                let mut acts = Vec::with_capacity(na);
                let mut act = vec![0.0f32; c.n_ff];
                for a in 0..na {
                    // the products come out as [row][token]: with one token the columns are contiguous
                    let kernel = |g: &[f32], u: &[f32], out: &mut [f32]| {
                        self.dispatch
                            .swiglu_oai(g, u, SWIGLU_ALPHA, SWIGLU_LIMIT, out)
                            .map_err(|err| ModelError::Invalid(format!("activation kernel: {err}")))
                    };
                    if na == 1 {
                        kernel(gate, up, &mut act)?;
                    } else {
                        let g: Vec<f32> = (0..c.n_ff).map(|r| gate[r * na + a]).collect();
                        let u: Vec<f32> = (0..c.n_ff).map(|r| up[r * na + a]).collect();
                        kernel(&g, &u, &mut act)?;
                    }
                    acts.push(self.quantize(&act)?);
                }
                down_jobs.push(MatvecJob {
                    matrix: layer.down.clone(),
                    first_row: ex * e,
                    rows: e,
                    acts,
                    bias: Some(Bias {
                        data: layer.down_b.clone(),
                        offset: ex * e,
                    }),
                });
            }
            lap!(activation);
            let downs = self.run_region(down_jobs)?;
            let mut active_slot = vec![usize::MAX; c.n_expert];
            for (i, ex) in active.iter().enumerate() {
                active_slot[*ex] = i;
            }
            for (t, x) in xs.iter_mut().enumerate() {
                let mut moe = vec![0.0f32; e];
                for (slot, (ex, weight)) in chosen[t].iter().enumerate() {
                    let down = &downs[active_slot[*ex]];
                    let na = per_expert[*ex].len();
                    let a = index_in_expert[t][slot];
                    for (r, m) in moe.iter_mut().enumerate() {
                        *m += weight * down[r * na + a];
                    }
                }
                for (xi, m) in x.iter_mut().zip(&moe) {
                    *xi += m;
                }
            }
            lap!(down_region);
        }

        state.profile.tokens += n as u32;
        state.tokens.truncate(pos0);
        state.tokens.extend_from_slice(tokens);
        Ok(xs)
    }

    /// Run `tokens` (positions `pos0..`) through all layers as one batch. With `want_logits` the logits
    /// of the last token are computed into `state.logits` and its greedy successor is returned.
    fn forward_chunk(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
    ) -> Result<Option<u32>, ModelError> {
        let xs = self.forward_hidden(state, tokens, pos0)?;
        let Some(last) = xs.last().filter(|_| want_logits) else {
            return Ok(None);
        };
        let started = std::time::Instant::now();
        let next = self.next_from_hidden(state, last)?;
        state.profile.lm_head += started.elapsed();
        Ok(Some(next))
    }

    /// Feed `tokens` at positions `pos0..` as one batch (their keys and values join the cache) and return the
    /// logits after each of them, in order; `state.logits` holds the last set. The values are bit for bit what
    /// feeding the tokens one at a time gives, which is what lets speculative decoding stay exact. The output
    /// projection reads its weights once for all the tokens.
    pub fn logits_after_each(
        &self,
        state: &mut State,
        tokens: &[u32],
        pos0: usize,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let xs = self.forward_hidden(state, tokens, pos0)?;
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        let started = std::time::Instant::now();
        let n = xs.len();
        let mut acts = Vec::with_capacity(n);
        let mut h = vec![0.0f32; self.config.n_embd];
        for x in &xs {
            ops::rms_norm(x, &self.output_norm, self.config.rms_eps, &mut h);
            acts.push(self.quantize(&h)?);
        }
        let flat = self
            .run_region(vec![MatvecJob {
                matrix: self.output.clone(),
                first_row: 0,
                rows: self.config.vocab,
                acts,
                bias: None,
            }])?
            .remove(0);
        let vocab = self.config.vocab;
        let all: Vec<Vec<f32>> = (0..n)
            .map(|t| (0..vocab).map(|r| flat[r * n + t]).collect())
            .collect();
        state.logits.clone_from(&all[n - 1]);
        state.profile.lm_head += started.elapsed();
        Ok(all)
    }

    /// Feed `prompt` and then generate up to `max_new` tokens greedily, stopping early on `stop`.
    pub fn generate_greedy(
        &self,
        state: &mut State,
        prompt: &[u32],
        max_new: usize,
        stop: &[u32],
    ) -> Result<Vec<u32>, ModelError> {
        let mut next = self.prefill(state, prompt, 0)?.unwrap_or(0);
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
    fn the_kar_probe_loses_less_with_more_levels_and_keeps_q8_0_layout() {
        // pseudo-random Q8_0 blocks with varied scales
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut bytes = Vec::new();
        for b in 0..4096u32 {
            bytes.extend_from_slice(&f32_to_half_bits(0.001 * (1 + b % 7) as f32).to_le_bytes());
            bytes.extend((0..BLOCK).map(|_| ((next() % 255) as i32 - 127) as i8 as u8));
        }
        let values = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .as_chunks::<Q8_0_BYTES>()
                .0
                .iter()
                .flat_map(|blk| {
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    blk[2..].iter().map(move |q| d * f32::from(*q as i8))
                })
                .collect()
        };
        let original = values(&bytes);
        let error = |levels| {
            let out = kar_roundtrip_q8_0(&bytes, levels, "t").unwrap();
            assert_eq!(out.len(), bytes.len());
            let got = values(&out);
            let num: f64 = original
                .iter()
                .zip(&got)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let den: f64 = original.iter().map(|a| f64::from(*a).powi(2)).sum();
            (num / den).sqrt()
        };
        let (e2, e4, e8) = (error(2), error(4), error(8));
        assert!(e2 > e4 && e4 > e8, "{e2} {e4} {e8}");
        assert!(e8 < 0.02, "{e8}");
    }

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
