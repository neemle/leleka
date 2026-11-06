//! Moved out of rust_quant.rs by STRA-338 (same module path as before).

use super::*;
fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}
/// Special inputs in three of every five rounds: ties of magnitude with both signs, zero blocks, rounding-half cases.
fn apply_special_case(round: usize, scale: f32, x: &mut [f32]) {
    if round % 5 == 1 {
        x[3] = 7.0 * scale;
        x[200] = -7.0 * scale;
        x[256..512].fill(0.0);
    }
    if round % 5 == 2 {
        let m = x[..256].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        x[10] = -m;
        x[11] = m;
    }
    if round % 5 == 3 {
        for (i, v) in x.iter_mut().enumerate().take(256) {
            *v = (i as f32 - 128.0) * 0.5;
        }
    }
}
fn round_input(round: usize, nb: usize, seed: &mut u64) -> Vec<f32> {
    let scale = [1e-6f32, 1e-3, 0.5, 3.0, 1e3, 3e4][round % 6];
    let mut x: Vec<f32> = (0..nb * 256).map(|_| ((xorshift(seed) % 200001) as f32 - 100000.0) * scale / 1e5).collect();
    apply_special_case(round, scale, &mut x);
    x
}
/// Output blocks whose `bsums` start as the block index, so a block left untouched is told apart from a zeroed one.
fn marked_blocks(nb: usize) -> Vec<Q8K> {
    let mut blocks = vec![Q8K::default(); nb];
    for (i, p) in blocks.iter_mut().enumerate() {
        p.bsums = [i as i16; 16];
    }
    blocks
}
fn assert_blocks_equal(round: usize, a: &[Q8K], b: &[Q8K]) {
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        assert_eq!(p.d.to_bits(), q.d.to_bits(), "d round {round} block {i}");
        assert_eq!(p.qs, q.qs, "qs round {round} block {i}");
        assert_eq!(p.bsums, q.bsums, "bsums round {round} block {i}");
    }
}
#[test]
fn q8_k_avx2_is_bitwise_q8_k() {
    if !super::super::rust_simd::avx2_ok() {
        eprintln!("SKIP");
        return;
    }
    let mut seed = 0x7a11_5eed_0102_0304u64;
    for round in 0..400 {
        let nb = 10;
        let x = round_input(round, nb, &mut seed);
        let (mut a, mut b) = (marked_blocks(nb), marked_blocks(nb));
        q8_k(&x, &mut a);
        // SAFETY: avx2_ok() above; x holds nb * 256 floats for nb blocks.
        unsafe {
            q8_k_avx2(&x, &mut b);
        }
        assert_blocks_equal(round, &a, &b);
    }
}
