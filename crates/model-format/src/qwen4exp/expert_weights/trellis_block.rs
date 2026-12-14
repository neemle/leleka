//! Decoder of one trellis-coded block: 256 3-bit symbols as a little-endian bit stream, tail-biting. The state of
//! weight `t` is the 12-bit window of the stream that starts at bit `3 t` (wrapping at the end of the block), and its
//! value is one of 256 Gaussian mid-quantiles chosen by the top byte of `state * golden ratio`.

pub(super) const BLOCK_WEIGHTS: usize = 256;
pub(super) const CODE_BYTES: usize = 96;
/// Bytes of one block of 256 weights in a stage file: the codes and the f16 scale.
pub const BLOCK_BYTES: usize = CODE_BYTES + 2;
const SYMBOL_BITS: usize = 3;
const STATE_MASK: u32 = 0xfff;
const GOLDEN: u32 = 0x9e37_79b1;

/// 256 int8 values at the mid-quantiles of a Gaussian, ascending; the outermost is 127.
pub fn gaussian_levels() -> [i8; 256] {
    const STEP: f64 = 1e-5;
    let density = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let (mut x, mut mass) = (0.0f64, 0.0f64);
    let upper: Vec<f64> = (0..128)
        .map(|i| {
            while mass < (f64::from(i) + 0.5) / 256.0 {
                mass += density(x + STEP / 2.0) * STEP;
                x += STEP;
            }
            x
        })
        .collect();
    let mut levels = [0i8; 256];
    for (i, quantile) in upper.iter().enumerate() {
        let value = (quantile / upper[127] * 127.0).round() as i8;
        levels[128 + i] = value;
        levels[127 - i] = -value;
    }
    levels
}

/// The int8 values of one block of `CODE_BYTES` code bytes.
pub fn decode(code: &[u8], levels: &[i8; 256], out: &mut [i8; BLOCK_WEIGHTS]) {
    let code: &[u8; CODE_BYTES] = code.try_into().expect("a block of code bytes");
    for (t, value) in out.iter_mut().enumerate() {
        let first = t * SYMBOL_BITS;
        let window = (0..3).fold(0u32, |window, n| window | u32::from(code[(first / 8 + n) % CODE_BYTES]) << (8 * n));
        let state = (window >> (first % 8)) & STATE_MASK;
        *value = levels[(state.wrapping_mul(GOLDEN) >> 24) as usize];
    }
}
