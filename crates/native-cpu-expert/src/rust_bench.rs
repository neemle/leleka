//! Numerical host portion of Original native_expert_parity.cpp.
//! GPU comparisons, CLI/model loaders and measurements are supplied by the
//! caller. These arrays are numerical values, never authenticated model owners.
use super::rust_ggml::{Kind, NativeFormat};
use super::rust_model_quant::ChunkSpan;
use super::{Error, Result};

fn zeros<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, T::default);
    Ok(v)
}

/// Standard MT19937 integer recurrence. The float distribution below is the
/// GNU libstdc++ polar/generate_canonical<float,24> policy used on Linux.
pub struct Mt19937 {
    words: [u32; 624],
    cursor: usize,
}
impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut words = [0; 624];
        words[0] = seed;
        for i in 1..624 {
            words[i] = 1812433253u32.wrapping_mul(words[i - 1] ^ (words[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Self { words, cursor: 624 }
    }
    pub fn next_u32(&mut self) -> u32 {
        if self.cursor == 624 {
            for i in 0..624 {
                let v = (self.words[i] & 0x80000000) | (self.words[(i + 1) % 624] & 0x7fffffff);
                self.words[i] = self.words[(i + 397) % 624] ^ (v >> 1) ^ if v & 1 != 0 { 0x9908b0df } else { 0 };
            }
            self.cursor = 0;
        }
        let mut v = self.words[self.cursor];
        self.cursor += 1;
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680;
        v ^= (v << 15) & 0xefc60000;
        v ^= v >> 18;
        v
    }
    fn canonical(&mut self) -> f32 {
        let v = self.next_u32() as f32 / 4294967296.0f32;
        if v >= 1.0 { f32::from_bits(0x3f7fffff) } else { v }
    }
    /// GNU uniform_int_distribution<int>(-100,100) for a 32-bit MT engine:
    /// multiplication downscaling with rejection of its low-word bias.
    pub fn signed_100(&mut self) -> i32 {
        loop {
            let p = self.next_u32() as u64 * 201;
            if p as u32 >= 201u32.wrapping_neg() % 201 {
                return (p >> 32) as i32 - 100;
            }
        }
    }
}
pub struct NormalFloat {
    saved: Option<f32>,
}
impl Default for NormalFloat {
    fn default() -> Self {
        Self { saved: None }
    }
}
impl NormalFloat {
    pub fn next(&mut self, rng: &mut Mt19937) -> f32 {
        let v = if let Some(v) = self.saved.take() {
            v
        } else {
            loop {
                let x = 2.0 * rng.canonical() - 1.0;
                let y = 2.0 * rng.canonical() - 1.0;
                let r = x * x + y * y;
                if r <= 1.0 && r != 0.0 {
                    let m = (-2.0 * r.ln() / r).sqrt();
                    self.saved = Some(x * m);
                    break y * m;
                }
            }
        };
        v * 1.0 + 0.0
    }
}

pub fn relative_l1(actual: &[f32], reference: &[f32]) -> Result<f64> {
    if actual.len() != reference.len() {
        return Err(Error::Shape);
    }
    let (mut n, mut d) = (0.0f64, 0.0f64);
    for i in 0..actual.len() {
        n += (actual[i] as f64 - reference[i] as f64).abs();
        d += (reference[i] as f64).abs();
    }
    Ok(n / (d + 1e-30))
}
pub fn bit_differences(actual: &[f32], reference: &[f32]) -> Result<usize> {
    if actual.len() != reference.len() {
        return Err(Error::Shape);
    }
    Ok(actual.iter().zip(reference).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
}
pub struct DequantizedExpert {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}
pub fn dequantize_expert(f: &NativeFormat, blob: &[u8]) -> Result<DequantizedExpert> {
    f.validate()?;
    if blob.len() != f.bytes {
        return Err(Error::Shape);
    }
    let n = f.n_embd.checked_mul(f.n_ff).ok_or(Error::Shape)?;
    let mut gate = zeros(n)?;
    let mut up = zeros(n)?;
    let mut down = zeros(n)?;
    dequantize_gate_up(f, blob, (&mut gate, &mut up))?;
    dequantize_down(f, blob, &mut down)?;
    Ok(DequantizedExpert { gate, up, down })
}
fn dequantize_gate_up(f: &NativeFormat, blob: &[u8], out: (&mut [f32], &mut [f32])) -> Result<()> {
    let (gate, up) = out;
    for r in 0..f.n_ff {
        super::rust_dequant::dequantize(
            f.gu,
            &blob[r * f.gu_row..(r + 1) * f.gu_row],
            &mut gate[r * f.n_embd..(r + 1) * f.n_embd],
        )?;
        super::rust_dequant::dequantize(
            f.gu,
            &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row],
            &mut up[r * f.n_embd..(r + 1) * f.n_embd],
        )?;
    }
    Ok(())
}
fn dequantize_down(f: &NativeFormat, blob: &[u8], down: &mut [f32]) -> Result<()> {
    for r in 0..f.n_embd {
        super::rust_dequant::dequantize(
            f.down,
            &blob[f.down_offset + r * f.down_row..f.down_offset + (r + 1) * f.down_row],
            &mut down[r * f.n_ff..(r + 1) * f.n_ff],
        )?;
    }
    Ok(())
}
pub fn float_oracle(f: &NativeFormat, blob: &[u8], input: &[f32]) -> Result<Vec<f32>> {
    f.validate()?;
    if input.is_empty() || input.len() % f.n_embd != 0 {
        return Err(Error::Shape);
    }
    let w = dequantize_expert(f, blob)?;
    let mut out = zeros(input.len())?;
    let mut hidden = zeros(f.n_ff)?;
    for (x, o) in input.chunks_exact(f.n_embd).zip(out.chunks_exact_mut(f.n_embd)) {
        oracle_hidden(f, &w, x, &mut hidden);
        oracle_down(f, &w, &hidden, o);
    }
    Ok(out)
}
fn oracle_hidden(f: &NativeFormat, w: &DequantizedExpert, x: &[f32], hidden: &mut [f32]) {
    for (r, h) in hidden.iter_mut().enumerate() {
        let (mut g, mut u) = (0.0f64, 0.0f64);
        for (i, &x) in x.iter().enumerate() {
            g += w.gate[r * f.n_embd + i] as f64 * x as f64;
            u += w.up[r * f.n_embd + i] as f64 * x as f64;
        }
        *h = (g / (1.0 + (-g).exp()) * u) as f32;
    }
}
fn oracle_down(f: &NativeFormat, w: &DequantizedExpert, hidden: &[f32], o: &mut [f32]) {
    for (r, o) in o.iter_mut().enumerate() {
        let mut value = 0.0f64;
        for (i, &h) in hidden.iter().enumerate() {
            value += w.down[r * f.n_ff + i] as f64 * h as f64;
        }
        *o = value as f32;
    }
}
pub fn synthetic_blob(f: &NativeFormat, seed: u32) -> Result<Vec<u8>> {
    f.validate()?;
    let mut out = zeros(f.bytes)?;
    let mut rng = Mt19937::new(seed);
    let mut nd = NormalFloat::default();
    for (kind, rows, cols, offset) in
        [(f.gu, f.n_ff, f.n_embd, 0), (f.gu, f.n_ff, f.n_embd, f.up_offset), (f.down, f.n_embd, f.n_ff, f.down_offset)]
    {
        let w = synthetic_weights(rows, cols, (&mut nd, &mut rng))?;
        quantize_part(kind, &w, &mut out[offset..], (rows, cols))?;
    }
    Ok(out)
}
fn synthetic_weights(rows: usize, cols: usize, noise: (&mut NormalFloat, &mut Mt19937)) -> Result<Vec<f32>> {
    let (nd, rng) = noise;
    let n = rows.checked_mul(cols).ok_or(Error::Shape)?;
    let mut w = zeros(n)?;
    for r in 0..rows {
        let scale = 0.02f32 * (0.5f32 + (r % 7) as f32 / 7.0f32);
        for c in 0..cols {
            w[r * cols + c] = scale * nd.next(rng);
        }
    }
    Ok(w)
}
/// Quantises `w` into the front of `dest` (the part of the blob that starts at the tensor's offset).
fn quantize_part(kind: Kind, w: &[f32], dest: &mut [u8], dims: (usize, usize)) -> Result<()> {
    let (rows, cols) = dims;
    let imatrix = if super::rust_model_quant::requires_imatrix(kind) {
        let mut v = zeros(cols)?;
        v.fill(1.0);
        Some(v)
    } else {
        None
    };
    let bytes = kind.row_bytes(cols)?.checked_mul(rows).ok_or(Error::Shape)?;
    let span = ChunkSpan { start: 0, nrows: rows, n_per_row: cols };
    super::rust_model_quant::quantize_chunk(kind, w, &mut dest[..bytes], span, imatrix.as_deref())?;
    Ok(())
}
pub fn check_inputs(seed: u32, rows: usize, width: usize) -> Result<Vec<f32>> {
    let mut rng = Mt19937::new(11u32.wrapping_add(seed));
    let mut nd = NormalFloat::default();
    let mut x = zeros(rows.checked_mul(width).ok_or(Error::Shape)?)?;
    for x in &mut x {
        *x = nd.next(&mut rng);
    }
    Ok(x)
}
pub struct Q5OneMinCase {
    pub weights: Vec<u8>,
    pub input: Vec<f32>,
    pub width: usize,
    pub rows: usize,
}
pub fn q5_one_min_case() -> Result<Q5OneMinCase> {
    let (rows, width) = (64, 640);
    let mut rng = Mt19937::new(5);
    let mut nd = NormalFloat::default();
    let mut w = zeros(rows * width)?;
    for w in &mut w {
        *w = 0.3 + 0.05 * nd.next(&mut rng);
    }
    let mut x = zeros(width)?;
    for x in &mut x {
        *x = 0.01 * (rng.signed_100() as f32 + 0.45);
    }
    let mut weights = zeros(rows * Kind::Q5One.row_bytes(width)?)?;
    let span = ChunkSpan { start: 0, nrows: rows, n_per_row: width };
    super::rust_model_quant::quantize_chunk(Kind::Q5One, &w, &mut weights, span, None)?;
    Ok(Q5OneMinCase { weights, input: x, width, rows })
}
