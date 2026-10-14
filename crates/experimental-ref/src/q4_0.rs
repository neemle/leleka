//! Q4_0 KV storage (`include/strata/kernels/kv_q4.hpp`, `src/kernels/cuda/kv_q4.cu`, PR #21 of the Original).
//!
//! ggml's q4_0: 32 values per block = an fp16 scale + 16 bytes of 4-bit codes (18 bytes). Element `j`
//! (j < 16) sits in the low nibble of `qs[j]`, element `j + 16` in the high one. A KV head of 256 values is
//! 8 blocks = 144 bytes; a cell (K and V of 2 heads) is 576 bytes, against 1,056 in INT8.
//!
//! LOSSY: the 4-bit rounding is the only loss (the FWHT rotation is exact). Experimental, never a default.
//!
//! The quantizer here follows the CUDA kernel (`q4_group`): the scale is `value of largest |x| / -8`, ties in
//! `|x|` resolve to the *larger value* (the Original's "deterministic group maximum added on merge"), the code
//! is `clamp(trunc(x * (1/d) + 8.5), 0, 15)`. The Original's host reference in `kv_q4_parity.cpp`
//! ([`quantize_group_host_reference`]) resolves a tie to the first element instead; the two differ only when two
//! elements of one group have equal magnitude and opposite sign.
//!
//! `nvcc` contracts `x * id + 8.5f` into a fused multiply-add by default (`--fmad=true`); [`Contraction`]
//! names both evaluations so the choice is explicit. [`Contraction::Fused`] models the device,
//! [`Contraction::Separate`] models a host compiled with `-ffp-contract=off`. They differ only when `x * id`
//! lies within one rounding error of an integer boundary of the code.

use crate::f16::{f16_from_f32, f32_from_f16};

pub const QK4_0: usize = 32;
/// `sizeof(block_q4_0)` (`#pragma pack(1)`): fp16 scale + 16 code bytes.
pub const BLOCK_BYTES: usize = 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ4_0 {
    /// fp16 bits of the scale.
    pub d: u16,
    pub qs: [u8; QK4_0 / 2],
}

impl BlockQ4_0 {
    pub fn to_bytes(self) -> [u8; BLOCK_BYTES] {
        let mut out = [0; BLOCK_BYTES];
        out[..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..].copy_from_slice(&self.qs);
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Self {
        assert!(bytes.len() >= BLOCK_BYTES);
        let mut qs = [0; 16];
        qs.copy_from_slice(&bytes[2..BLOCK_BYTES]);
        Self { d: u16::from_le_bytes([bytes[0], bytes[1]]), qs }
    }
    /// The signed 4-bit code of element `t` (0..32), `(nibble) - 8`.
    pub fn code(&self, t: usize) -> i32 {
        let byte = self.qs[t % 16];
        if t < 16 { i32::from(byte & 0x0F) - 8 } else { i32::from(byte >> 4) - 8 }
    }
    /// Gather output (`kv_gather_q4_kernel`): `f16(code * d)` as fp16 bits.
    pub fn gather_bits(&self, t: usize) -> u16 {
        f16_from_f32(self.code(t) as f32 * f32_from_f16(self.d))
    }
    /// The dequantized value the attention kernels read (`load8_q4`): `code * d`, unrounded to fp16.
    pub fn dequant(&self, t: usize) -> f32 {
        self.code(t) as f32 * f32_from_f16(self.d)
    }
}

/// How `x * id + 8.5f` is evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contraction {
    /// One multiplication and one addition, each rounded (host with `-ffp-contract=off`).
    Separate,
    /// A single fused multiply-add (what `nvcc --fmad=true` emits for the kernel).
    Fused,
}

fn code_of(x: f32, id: f32, c: Contraction) -> u8 {
    let y = match c {
        Contraction::Separate => x * id + 8.5,
        Contraction::Fused => x.mul_add(id, 8.5),
    };
    // __float2int_rz: truncation toward zero, saturating, NaN -> 0 (identical to Rust `as`).
    let q = y as i32;
    q.clamp(0, 15) as u8
}

/// The largest-magnitude element per the kernel's warp reduction: lexicographic `(|x|, x)` maximum via
/// xor-butterflies over 32 lanes (`a > amax || (a == amax && v > mval)`), evaluated lane by lane so a NaN
/// input behaves as on the device.
fn group_max(x: &[f32; QK4_0]) -> [f32; QK4_0] {
    let mut amax = x.map(f32::abs);
    let mut mval = *x;
    let mut o = 16;
    while o > 0 {
        let (a0, v0) = (amax, mval);
        for lane in 0..QK4_0 {
            let a = a0[lane ^ o];
            let v = v0[lane ^ o];
            if a > amax[lane] || (a == amax[lane] && v > mval[lane]) {
                amax[lane] = a;
                mval[lane] = v;
            }
        }
        o >>= 1;
    }
    mval
}

/// Quantize 32 values like `q4_group` + `q4_store` of the kernel.
pub fn quantize_group(x: &[f32; QK4_0], c: Contraction) -> BlockQ4_0 {
    let mval = group_max(x)[0]; // every lane agrees
    let d = mval / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut codes = [0u8; QK4_0];
    for (code, v) in codes.iter_mut().zip(x) {
        *code = code_of(*v, id, c);
    }
    let mut qs = [0u8; 16];
    for t in 0..16 {
        qs[t] = codes[t] | (codes[t + 16] << 4);
    }
    BlockQ4_0 { d: f16_from_f32(d), qs }
}

/// The Original's host reference (`quantize_block_q4_0_host` in `kv_q4_parity.cpp`), separate operations.
pub fn quantize_group_host_reference(x: &[f32; QK4_0]) -> BlockQ4_0 {
    quantize_group_host_reference_with(x, Contraction::Separate)
}

/// The same host reference with the contraction of the compiler that built it (`-ffp-contract=fast` on a
/// machine with FMA fuses `x[i] * id + 8.5f`).
pub fn quantize_group_host_reference_with(x: &[f32; QK4_0], c: Contraction) -> BlockQ4_0 {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for v in x {
        if amax < v.abs() {
            amax = v.abs();
            max_val = *v;
        }
    }
    let d = max_val / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut qs = [0u8; 16];
    for i in 0..16 {
        qs[i] = code_of(x[i], id, c) | (code_of(x[i + 16], id, c) << 4);
    }
    BlockQ4_0 { d: f16_from_f32(d), qs }
}

/// One KV head of `head_dim` (a multiple of 32) values -> `head_dim / 32` blocks.
pub fn quantize_head(x: &[f32], c: Contraction) -> Vec<BlockQ4_0> {
    assert!(x.len().is_multiple_of(QK4_0));
    x.chunks_exact(QK4_0)
        .map(|g| quantize_group(g.try_into().expect("group"), c))
        .collect()
}

/// Bytes per cell and KV head (`kv_q4_bytes_per_head`): 8 blocks of 32 for head_dim 256 -> 144.
pub const fn bytes_per_head(head_dim: usize) -> u64 {
    (head_dim / QK4_0 * BLOCK_BYTES) as u64
}

/// Bytes per cell (one token, one layer): K and V of every KV head (`kv_q4_bytes_per_cell`).
pub const fn bytes_per_cell(n_head_kv: usize, head_dim: usize) -> u64 {
    n_head_kv as u64 * bytes_per_head(head_dim) * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }
    fn group(seed: &mut u64, scale: f32) -> [f32; 32] {
        let mut g = [0.0; 32];
        for v in g.iter_mut() {
            *v = ((xorshift(seed) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale;
        }
        g
    }

    #[test]
    fn sizes_match_the_documented_layout() {
        assert_eq!(std::mem::size_of::<[u8; BLOCK_BYTES]>(), 18);
        assert_eq!(bytes_per_head(256), 144);
        assert_eq!(bytes_per_cell(2, 256), 576);
    }

    #[test]
    fn byte_round_trip() {
        let mut seed = 5;
        let b = quantize_group(&group(&mut seed, 4.0), Contraction::Separate);
        assert_eq!(BlockQ4_0::from_bytes(&b.to_bytes()), b);
    }

    #[test]
    fn host_reference_equals_kernel_without_ties() {
        let mut seed = 99;
        for i in 0..2000 {
            let g = group(&mut seed, 1.0 + i as f32 * 0.01);
            assert_eq!(
                quantize_group(&g, Contraction::Separate),
                quantize_group_host_reference(&g),
                "{i}"
            );
        }
    }

    #[test]
    fn fused_and_separate_differ_only_in_rare_boundary_codes() {
        let mut seed = 7;
        let (mut total, mut diff) = (0, 0);
        for i in 0..4000 {
            let g = group(&mut seed, 0.5 + i as f32 * 0.003);
            let a = quantize_group(&g, Contraction::Separate);
            let b = quantize_group(&g, Contraction::Fused);
            assert_eq!(a.d, b.d);
            total += 1;
            diff += usize::from(a != b);
        }
        // a code flips only when x * id + 8.5 lands within one ULP of an integer
        assert!(diff * 20 < total, "{diff} of {total}");
    }

    #[test]
    fn tie_in_magnitude_resolves_to_the_larger_value_in_the_kernel_only() {
        let mut g = [0.25; 32];
        g[3] = -2.0;
        g[20] = 2.0;
        let kernel = quantize_group(&g, Contraction::Separate);
        let host = quantize_group_host_reference(&g);
        // kernel: mval = +2, d = -0.25; host: first max is g[3] = -2, d = +0.25
        assert_eq!(f32_from_f16(kernel.d), -0.25);
        assert_eq!(f32_from_f16(host.d), 0.25);
        assert_ne!(kernel, host);
    }

    #[test]
    fn the_largest_element_always_reaches_a_boundary_code() {
        let mut seed = 31;
        for _ in 0..500 {
            let g = group(&mut seed, 10.0);
            let b = quantize_group(&g, Contraction::Separate);
            let imax = (0..32)
                .max_by(|&i, &j| g[i].abs().partial_cmp(&g[j].abs()).unwrap())
                .unwrap();
            // d = max / -8, so x / d = -8 -> code 0 (the extreme negative nibble)
            assert_eq!(b.code(imax) + 8, 0, "{:?}", g[imax]);
        }
    }

    #[test]
    fn all_zero_group_has_zero_scale_and_mid_codes() {
        let b = quantize_group(&[0.0; 32], Contraction::Fused);
        // d = (+0) / -8 = -0.0: the stored scale is a negative zero, as in the kernel
        assert_eq!(b.d, 0x8000);
        assert_eq!(f32_from_f16(b.d), 0.0);
        // x * 0 + 8.5 truncates to 8
        assert!(b.qs.iter().all(|q| *q == 0x88));
        assert_eq!(b.gather_bits(5), 0x8000); // 0 * -0.0
        assert_eq!(quantize_group_host_reference(&[0.0; 32]), b);
    }

    #[test]
    fn nibble_placement_and_gather() {
        let mut g = [0.0f32; 32];
        for (i, v) in g.iter_mut().enumerate() {
            *v = (i as f32 - 15.5) / 4.0;
        }
        let b = quantize_group(&g, Contraction::Separate);
        for t in 0..32 {
            let want = b.code(t);
            let nib = if t < 16 { b.qs[t] & 0xF } else { b.qs[t - 16] >> 4 };
            assert_eq!(i32::from(nib) - 8, want);
            assert_eq!(
                b.gather_bits(t),
                f16_from_f32(want as f32 * f32_from_f16(b.d))
            );
        }
    }
}
