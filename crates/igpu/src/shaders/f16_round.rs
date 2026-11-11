//! The WGSL helper that rounds a float to half precision.

#[allow(unused_imports)]
use super::*;


/// `f16_round(x)`: round a non-negative float to the nearest half-precision value (ties to even), as a
/// float. ggml stores the scale of a Q8_0 block as a half, so the product must use the rounded scale. The
/// round trip through `pack2x16float`/`unpack2x16float` is not usable: the compiler folds it away.
pub(super) const F16_ROUND: &str = r#"
fn f16_round(x: f32) -> f32 {
    if (x < 6.103515625e-5) {
        return round(x * 16777216.0) / 16777216.0;
    }
    let b = bitcast<u32>(x);
    return bitcast<f32>((b + 0x0FFFu + ((b >> 13u) & 1u)) & 0xFFFFE000u);
}
"#;
