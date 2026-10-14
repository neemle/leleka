//! The Original's counter-based uniform generator.
//!
//! Transcribed from `philox4x32_round` / `philox_uniform` in
//! `engine/strata/src/kernels/cuda/sampler.cu` (host twin: `host_philox_uniform`
//! in `sampler_parity.cpp`). NOTE: this is "Philox-shaped", not the textbook
//! Philox4x32-10: the multipliers are the golden-ratio constants
//! `0x9E3779B9` / `0xBB67AE85` and the round key is the bare round index
//! `(i, 0)` with no Weyl key bumping. The Original's constants are kept as-is;
//! do not "fix" them to the published Philox ones.

const M0: u32 = 0x9E37_79B9;
const M1: u32 = 0xBB67_AE85;

#[inline]
fn mulhi(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) >> 32) as u32
}

/// One round: `(c0,c1,c2,c3) -> (hi1^c1^k0, lo1, hi0^c3^k1, lo0)`.
#[inline]
fn round(c: [u32; 4], k0: u32, k1: u32) -> [u32; 4] {
    let hi0 = mulhi(M0, c[0]);
    let hi1 = mulhi(M1, c[2]);
    let lo0 = M0.wrapping_mul(c[0]);
    let lo1 = M1.wrapping_mul(c[2]);
    [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
}

/// The four raw state words after the ten rounds (counter low, counter high,
/// seed low, seed high on entry).
pub fn philox_words(seed: u64, counter: u64) -> [u32; 4] {
    let mut c = [
        counter as u32,
        (counter >> 32) as u32,
        seed as u32,
        (seed >> 32) as u32,
    ];
    for i in 0..10u32 {
        c = round(c, i, 0);
    }
    c
}

/// `philox_uniform(seed, counter)`: 24 mantissa bits of word 0, uniform in
/// `[0, 1)` and never `1.0`. The product `(c0 >> 8) as f32 * 2^-24` is exact.
pub fn philox_uniform(seed: u64, counter: u64) -> f32 {
    let words = philox_words(seed, counter);
    (words[0] >> 8) as f32 * (1.0f32 / 16_777_216.0f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_is_in_unit_interval_and_deterministic() {
        for counter in [
            0u64,
            1,
            2,
            u64::from(u32::MAX),
            u64::MAX,
            1 << 32,
            (1 << 32) + 7,
        ] {
            for seed in [0u64, 1, 123, u64::MAX, 1 << 40] {
                let a = philox_uniform(seed, counter);
                assert_eq!(a.to_bits(), philox_uniform(seed, counter).to_bits());
                assert!((0.0..1.0).contains(&a));
            }
        }
    }

    #[test]
    fn counter_and_seed_both_matter() {
        assert_ne!(philox_words(1, 2), philox_words(1, 3));
        assert_ne!(philox_words(1, 2), philox_words(2, 2));
        // high halves participate
        assert_ne!(philox_words(1, 2), philox_words(1, 2 | (1 << 32)));
        assert_ne!(philox_words(1, 2), philox_words(1 | (1 << 32), 2));
    }
}
