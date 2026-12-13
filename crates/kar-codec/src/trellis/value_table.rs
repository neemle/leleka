//! The int8 reconstruction value of every trellis state, computed from the state bits alone: one of 256 Gaussian
//! mid-quantiles, picked by the top byte of the state times the 32-bit golden ratio constant. Nothing is stored.

use super::STATES;

const GOLDEN: u32 = 0x9e37_79b1;

/// 256 int8 values at the mid-quantiles of a Gaussian, ascending; the outermost is 127.
pub fn gaussian_levels() -> [i8; 256] {
    let upper = upper_quantiles();
    let mut levels = [0i8; 256];
    for (i, quantile) in upper.iter().enumerate() {
        let value = (quantile / upper[127] * 127.0).round() as i8;
        levels[128 + i] = value;
        levels[127 - i] = -value;
    }
    levels
}

/// The 128 positive mid-quantiles of the unit Gaussian, by stepping through its density.
fn upper_quantiles() -> [f64; 128] {
    const STEP: f64 = 1e-5;
    let density = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let (mut x, mut mass) = (0.0f64, 0.0f64);
    std::array::from_fn(|i| {
        while mass < (i as f64 + 0.5) / 256.0 {
            mass += density(x + STEP / 2.0) * STEP;
            x += STEP;
        }
        x
    })
}

/// The value of every state.
pub fn state_values() -> Vec<i8> {
    let levels = gaussian_levels();
    (0..STATES as u32).map(|state| levels[(state.wrapping_mul(GOLDEN) >> 24) as usize]).collect()
}
