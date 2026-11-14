//! Host-side helpers of the MoE prefill GPU smoke test: FP16/BF16 conversions, Q8_0 blocks, deterministic patterns,
//! and HostGemm, the host stand-in for the closed cuBLAS GEMM adapter (it records calls and can poison an output word).

use super::{
    Context, DeviceBuffer, EXPERTS, Error, GdnGemm, GdnStream, GemmShape, HostGemm, Q8_0_BLOCK, Result, combine,
};

// ---------------------------------------------------------------- host numerics helpers
pub(super) fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn words_of(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect()
}
pub(super) fn halves_of(bytes: &[u8]) -> Vec<u16> {
    bytes.as_chunks::<2>().0.iter().map(|w| u16::from_le_bytes(*w)).collect()
}
pub(super) fn f16_bits(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        return f16_subnormal(sign, e, man);
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}
fn f16_subnormal(sign: u16, e: i32, man: u32) -> u16 {
    if e < -10 {
        return sign;
    }
    let m = man | 0x80_0000;
    let shift = (14 - e) as u32;
    let mut h = (m >> shift) as u16;
    let rem = m & ((1 << shift) - 1);
    let mid = 1 << (shift - 1);
    if rem > mid || (rem == mid && h & 1 == 1) {
        h += 1;
    }
    sign | h
}
pub(super) fn f16_value(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        let v = man as f32 * 2f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (man << 13))
}
pub(super) fn bf_bits(f: f32) -> u16 {
    let mut u = f.to_bits();
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}
pub(super) fn bf_value(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
pub(super) fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub(super) fn pattern(count: usize, salt: usize, modulus: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..count).map(|i| ((i * 7 + salt * 13) % modulus) as f32 * scale - offset).collect()
}
pub(super) fn close(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance * (1.0 + b.abs())
}

/// Q8_0 blocks of a `rows x cols` matrix and its exact FP16 dequantization.
pub(super) fn q8_0(rows: usize, cols: usize, salt: usize) -> (Vec<u8>, Vec<u16>) {
    let mut blocks = Vec::with_capacity(rows * cols / 32 * Q8_0_BLOCK);
    let mut half = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for b in 0..cols / 32 {
            let scale = f16_bits(0.0078125 * (1 + (r + b + salt) % 3) as f32);
            blocks.extend_from_slice(&scale.to_le_bytes());
            for j in 0..32 {
                let q = ((r * 31 + b * 17 + j * 5 + salt) % 41) as i32 - 20;
                blocks.push(q as i8 as u8);
                half.push(f16_bits(q as f32 * f16_value(scale)));
            }
        }
    }
    (blocks, half)
}
impl HostGemm {
    pub(super) fn run(&self, bf16: bool, [x, w, y]: [&DeviceBuffer<'_>; 3], shape: GemmShape) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        let mut xb = vec![0u8; x.len()];
        x.copy_to(&mut xb)?;
        let mut wb = vec![0u8; w.len()];
        w.copy_to(&mut wb)?;
        let mut yb = vec![0u8; y.len()];
        y.copy_to(&mut yb)?;
        let xh = halves_of(&xb);
        let wh = halves_of(&wb);
        let mut out = words_of(&yb);
        host_gemm(bf16, [&xh, &wh], &mut out, shape)?;
        self.poison_output(&mut out, shape);
        y.context.driver.api.copy_from(y.handle.ok_or(Error::ContextPoisoned)?, &bytes_of(&out))?;
        let mut captured = self.captured.borrow_mut();
        if !bf16 {
            captured.scratch.push((shape.rows, wh[..shape.rows * shape.depth].to_vec()));
        }
        captured.x.push((shape.depth, xb));
        captured.y.push((shape.rows, out));
        Ok(())
    }
    fn poison_output(&self, out: &mut [f32], shape: GemmShape) {
        let GemmShape { tokens, rows, ldy, .. } = shape;
        if self.poison.logits && rows == EXPERTS {
            out[tokens * ldy - 1] = f32::from_bits(0x7fc0_0001);
        }
        if self.poison.sg && rows == 1 {
            out[tokens - 1] = f32::from_bits(0x7fc0_0001);
        }
    }
}
fn half_value(bf16: bool, bits: u16) -> f32 {
    if bf16 { bf_value(bits) } else { f16_value(bits) }
}
/// Host transcription of the adapter GEMM: `out[t][n] = x . w` over four strided taps, plus `beta * out`.
fn host_gemm(bf16: bool, [xh, wh]: [&[u16]; 2], out: &mut [f32], shape: GemmShape) -> Result<()> {
    let value = |bits: u16| half_value(bf16, bits);
    let GemmShape { tokens, rows, depth, ldy, y_offset, beta } = shape;
    if xh.len() < tokens * depth || wh.len() < rows * depth || out.len() < tokens * ldy {
        return Err(Error::InvalidQwenShape);
    }
    for t in 0..tokens {
        for n in 0..rows {
            let mut acc = 0f32;
            for k in 0..4 {
                acc += value(xh[t * depth + (7 * n + k) % depth]) * value(wh[n * depth + (3 * k + n) % depth]);
            }
            // A tiny per-column ramp keeps every router logit distinct (no ties in the top-10 reference).
            let at = t * ldy + y_offset + n;
            out[at] = acc + n as f32 * 1e-4 + beta * out[at];
        }
    }
    Ok(())
}
impl GdnGemm for HostGemm {
    fn stream(&self) -> GdnStream {
        // The host stand-in copies synchronously on the default stream.
        GdnStream::default_stream()
    }
    fn f16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
        self.run(false, [x, w, y], shape)
    }
    fn bf16(&self, x: &DeviceBuffer<'_>, w: &DeviceBuffer<'_>, y: &DeviceBuffer<'_>, shape: GemmShape) -> Result<()> {
        self.run(true, [x, w, y], shape)
    }
}

// ---------------------------------------------------------------- buffers
pub(super) fn upload<'a>(context: &'a Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'a>> {
    let mut buffer = context.allocate(bytes.len())?;
    match buffer.copy_from(bytes) {
        Ok(()) => Ok(buffer),
        Err(primary) => combine(Err(primary), buffer.release()).map(|()| unreachable!()),
    }
}
pub(super) fn read(buffer: &DeviceBuffer<'_>) -> Result<Vec<u8>> {
    let mut out = vec![0; buffer.len()];
    buffer.copy_to(&mut out)?;
    Ok(out)
}
pub(super) fn mismatch<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidDriverValue(what))
}
