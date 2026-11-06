//! Typed views over encoded activations, the dot dispatch of the native row drivers, and their output stores.

#[allow(unused_imports)]
use super::*;

/// The encoded bytes of the activations in the first slots of an eight-slot array (the others are empty).
pub(super) fn raw_views<'a, const BYTES: usize>(act: &[&'a NativeActivation<BYTES>]) -> [&'a [u8]; 8] {
    let mut raw: [&[u8]; 8] = [&[]; 8];
    for t in 0..act.len() {
        raw[t] = act[t].raw();
    }
    raw
}
/// Views of `count` blocks of `T` over each encoded activation, in the first slots of an eight-slot array.
///
/// # Safety
/// Every `raw[t]` starts with at least `count` initialized blocks of `T` and is aligned for `T`: the bytes of a
/// `NativeActivation` that `quantize()` filled for the block type (see the module header), or the same bytes of a pool
/// bank.
pub(super) unsafe fn typed_blocks<'a, T>(raw: &[&'a [u8]], count: usize) -> [&'a [T]; 8] {
    let mut a: [&[T]; 8] = [&[]; 8];
    for t in 0..raw.len() {
        // SAFETY: the contract of this function.
        a[t] = unsafe { std::slice::from_raw_parts(raw[t].as_ptr().cast(), count) };
    }
    a
}
/// `typed_blocks` over the bytes of `act`.
///
/// # Safety
/// Every activation was quantized for the block type `T` with at least `count` blocks (checked by `check()`).
pub(super) unsafe fn typed_blocks_of<'a, T, const BYTES: usize>(
    act: &[&'a NativeActivation<BYTES>],
    count: usize,
) -> [&'a [T]; 8] {
    // SAFETY: the contract of this function.
    unsafe { typed_blocks(&raw_views(act)[..act.len()], count) }
}
/// One KQ256 weight row (Q4_K, Q5_1 or Q8_0) against `n` columns of each activation in `raw`.
///
/// # Safety
/// avx2_ok() holds, `kind` is one of the three, and `typed_blocks` holds for the block type of `kind` at `n` columns.
pub(super) unsafe fn dot_kq(kind: Kind, row: &[u8], n: usize, raw: &[&[u8]], out: &mut [f32]) {
    // SAFETY: the contract of this function.
    unsafe {
        match kind {
            Kind::Q4K => super::super::rust_kq::q4_k_dot(row, &typed_blocks::<Q8K>(raw, n / 256)[..raw.len()], out),
            Kind::Q5One => {
                super::super::rust_kq::q5_one_dot(row, &typed_blocks::<Q8One>(raw, n / 32)[..raw.len()], out)
            }
            Kind::Q8Zero => {
                super::super::rust_kq::q8_zero_dot(row, &typed_blocks::<Q8Zero>(raw, n / 32)[..raw.len()], out)
            }
            _ => unreachable!(),
        }
    }
}
/// One IQ weight row of Original type `id` against the Q8K activations `a`, in the 512-bit or the 256-bit kernel.
///
/// # Safety
/// avx2_ok() holds, and avx512_ok() with dq_ok() when `avx512`; `row` is a whole row of type `id`.
pub(super) unsafe fn dot_iq(avx512: bool, id: i32, row: &[u8], a: &[&[Q8K]], out: &mut [f32]) {
    // SAFETY: the contract of this function.
    unsafe {
        if avx512 {
            super::super::rust_iq::dot_multi512(id, row, a, out);
        } else {
            super::super::rust_iq::dot_multi256(id, row, a, out);
        }
    }
}
/// Store the dot results `v` of row `r` as cell `r` of outputs `base..base + v.len()`.
pub(super) fn store_column(out: &mut [&mut [f32]], base: usize, r: usize, v: &[f32]) {
    for t in 0..v.len() {
        out[base + t][r] = v[t];
    }
}
/// Store `silu(g) * u` of row `r` as cell `r` of outputs `base..base + g.len()`.
pub(super) fn store_silu_column(out: &mut [&mut [f32]], base: usize, r: usize, g: &[f32], u: &[f32]) {
    for t in 0..g.len() {
        out[base + t][r] = super::super::rust_simd::silu(g[t], u[t]);
    }
}
/// Gate row `r` of the interleaved gate/up blob of `f`.
pub(super) fn gate_bytes<'a>(f: &NativeFormat, blob: &'a [u8], r: usize) -> &'a [u8] {
    &blob[r * f.gu_row..(r + 1) * f.gu_row]
}
/// Up row `r` of the gate/up blob of `f`.
pub(super) fn up_bytes<'a>(f: &NativeFormat, blob: &'a [u8], r: usize) -> &'a [u8] {
    &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row]
}
