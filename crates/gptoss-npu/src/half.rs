//! Half-precision bits to f32.

use std::sync::OnceLock;

fn table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(to_f32_slow).collect())
}

fn to_f32_slow(bits: u16) -> f32 {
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

/// Convert `src` half bits into `dst` floats.
pub fn to_f32(src: &[u16], dst: &mut [f32]) {
    let t = table();
    for (d, s) in dst.iter_mut().zip(src) {
        *d = t[usize::from(*s)];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        let mut out = [0.0f32; 5];
        to_f32(&[0x3C00, 0xC000, 0x7BFF, 0x0001, 0x0000], &mut out);
        assert_eq!(out, [1.0, -2.0, 65504.0, 2f32.powi(-24), 0.0]);
    }
}
