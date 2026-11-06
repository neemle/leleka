//! Orthonormal 256-point Fast Walsh-Hadamard Transform (`fwht256_kernel` in `kv_q4.cu`).
//!
//! H is symmetric and orthonormal with scale 1/16, so it is its own inverse: the query is rotated with it,
//! the cache holds rotated K/V, the attention output (a mix of rotated values) is rotated back.
//!
//! Two forms are provided and are bit-identical for finite inputs without underflow:
//! * [`fwht256`] - the kernel's operation order (scale first, then log2(256) butterfly stages, low index
//!   bit first);
//! * [`fwht256_host_reference`] - the Original's host reference (`fwht256_host_reference` in
//!   `kv_q4_parity.cpp`): butterflies first, scale last.
//!   Multiplying by 2^-4 is exact, so the two orders agree unless a partial sum underflows.
//!   [`fwht256_warp_model`] re-derives the kernel's one-warp register/lane split literally; a test pins it
//!   to the stage loop.

pub const N: usize = 256;
pub const SCALE: f32 = 1.0 / 16.0;

/// Kernel order: scale, then Sylvester butterflies `(u + v, u - v)` for strides 1, 2, 4, ..., 128.
pub fn fwht256(src: &[f32; N], dst: &mut [f32; N]) {
    for i in 0..N {
        dst[i] = src[i] * SCALE;
    }
    let mut s = 1;
    while s < N {
        let mut i = 0;
        while i < N {
            for j in 0..s {
                let u = dst[i + j];
                let v = dst[i + j + s];
                dst[i + j] = u + v;
                dst[i + j + s] = u - v;
            }
            i += 2 * s;
        }
        s *= 2;
    }
}

/// The Original's host reference: butterflies, then the 1/16 scale.
pub fn fwht256_host_reference(x: &mut [f32; N]) {
    let mut s = 1;
    while s < N {
        let mut i = 0;
        while i < N {
            for j in 0..s {
                let u = x[i + j];
                let v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
            i += 2 * s;
        }
        s *= 2;
    }
    for v in x.iter_mut() {
        *v *= SCALE;
    }
}

/// `n_rows` consecutive rows, in place (`fwht256_inplace_cuda`).
pub fn fwht256_rows_in_place(data: &mut [f32]) {
    assert!(data.len().is_multiple_of(N), "rows of 256 floats");
    for row in data.chunks_exact_mut(N) {
        let src: [f32; N] = row.try_into().expect("row");
        let mut dst = [0.0; N];
        fwht256(&src, &mut dst);
        row.copy_from_slice(&dst);
    }
}

const WARP: usize = 32;
/// Registers per lane.
const EL_W: usize = N / WARP;

/// One warp of the kernel: lane `l` holds elements `i * 32 + l` in register `i` (8 registers). The five
/// low index bits are butterflied across lanes with `__shfl_xor_sync`, the three high bits across each
/// lane's registers. Literal transcription of the CUDA control flow.
pub fn fwht256_warp_model(src: &[f32; N]) -> [f32; N] {
    let mut reg = [[0.0f32; EL_W]; WARP];
    for (lane, regs) in reg.iter_mut().enumerate() {
        for (i, r) in regs.iter_mut().enumerate() {
            *r = src[i * WARP + lane] * SCALE;
        }
    }
    butterfly_across_lanes(&mut reg);
    butterfly_across_registers(&mut reg);
    let mut out = [0.0; N];
    for (lane, regs) in reg.iter().enumerate() {
        for (i, r) in regs.iter().enumerate() {
            out[i * WARP + lane] = *r;
        }
    }
    out
}

/// The five low index bits: `__shfl_xor_sync` butterflies across the lanes.
fn butterfly_across_lanes(reg: &mut [[f32; EL_W]; WARP]) {
    let mut h = 1;
    while h < WARP {
        let before = *reg;
        for lane in 0..WARP {
            for j in 0..EL_W {
                let val = before[lane][j];
                let val2 = before[lane ^ h][j];
                reg[lane][j] = if (lane & h) == 0 { val + val2 } else { val2 - val };
            }
        }
        h *= 2;
    }
}

/// The three high index bits: butterflies across each lane's registers.
fn butterfly_across_registers(reg: &mut [[f32; EL_W]; WARP]) {
    let mut h = WARP;
    while h < N {
        let step = h / WARP;
        for regs in reg.iter_mut() {
            let mut j = 0;
            while j < EL_W {
                for k in 0..step {
                    let x = regs[j + k];
                    let y = regs[j + k + step];
                    regs[j + k] = x + y;
                    regs[j + k + step] = x - y;
                }
                j += 2 * step;
            }
        }
        h *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
    }

    fn sample(seed: &mut u64) -> [f32; N] {
        let mut x = [0.0; N];
        for v in x.iter_mut() {
            *v = rng(seed);
        }
        x
    }

    #[test]
    fn warp_model_equals_stage_loop_bitwise() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..64 {
            let x = sample(&mut seed);
            let mut a = [0.0; N];
            fwht256(&x, &mut a);
            assert_eq!(a.map(f32::to_bits), fwht256_warp_model(&x).map(f32::to_bits));
        }
    }

    #[test]
    fn kernel_order_equals_host_reference_bitwise() {
        let mut seed = 1234567;
        for _ in 0..64 {
            let x = sample(&mut seed);
            let mut a = [0.0; N];
            fwht256(&x, &mut a);
            let mut b = x;
            fwht256_host_reference(&mut b);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
    }

    #[test]
    fn is_its_own_inverse_and_preserves_dot_products() {
        let mut seed = 42;
        let x = sample(&mut seed);
        let y = sample(&mut seed);
        let (mut hx, mut hy) = ([0.0; N], [0.0; N]);
        fwht256(&x, &mut hx);
        fwht256(&y, &mut hy);
        let dot =
            |a: &[f32; N], b: &[f32; N]| -> f64 { a.iter().zip(b).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum() };
        assert!((dot(&x, &y) - dot(&hx, &hy)).abs() < 1e-3);
        let mut back = [0.0; N];
        fwht256(&hx, &mut back);
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn basis_vector_maps_to_a_signed_flat_row() {
        // H e0 = 1/16 in every position (all +).
        let mut e = [0.0; N];
        e[0] = 1.0;
        let mut out = [0.0; N];
        fwht256(&e, &mut out);
        assert!(out.iter().all(|v| *v == SCALE));
        // H e1: signs alternate with the lowest index bit.
        let mut e = [0.0; N];
        e[1] = 1.0;
        fwht256(&e, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, if i & 1 == 0 { SCALE } else { -SCALE });
        }
    }
}
