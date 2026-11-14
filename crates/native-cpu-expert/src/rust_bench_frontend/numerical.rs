//! Small shared helpers of the expert benchmark: error mapping, zeroed allocations, relative and bit-level
//! comparisons, format and kernel-name lookup, the ggml and IQ4_NL row dots, and elapsed-time per iteration.

use super::{CString, Error, FF, H, Instant, Kind, NAMES, NT, NativeActivation, NativeFormat, Result, bench, cpu};

pub(super) fn numerical<T>(r: Result<T>) -> std::result::Result<T, String> {
    r.map_err(|e| format!("CPU benchmark: {e:?}"))
}
pub(super) fn zeros<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    v.resize_with(n, T::default);
    Ok(v)
}
pub(super) fn refs<const B: usize>(a: &[NativeActivation<B>]) -> Vec<&NativeActivation<B>> {
    a.iter().collect()
}
pub(super) fn outputs(v: &mut [f32], width: usize) -> Vec<&mut [f32]> {
    v.chunks_exact_mut(width).collect()
}
pub(super) fn rel(a: &[f32], b: &[f32]) -> std::result::Result<f64, String> {
    numerical(bench::relative_l1(a, b))
}
pub(super) fn bits(a: &[f32], b: &[f32]) -> std::result::Result<usize, String> {
    numerical(bench::bit_differences(a, b))
}
pub(super) fn name(kind: Kind) -> CString {
    CString::new(NAMES[kind.original_id() as usize]).unwrap()
}
pub(super) fn type_of(n: &str) -> i32 {
    NAMES.iter().position(|v| v.eq_ignore_ascii_case(n)).map_or(-1, |v| v as i32)
}
pub(super) fn native_fmt(g: i32, d: i32) -> std::result::Result<NativeFormat, String> {
    let gu = Kind::from_original(g).map_err(|_| format!("native experts: ggml-cpu has no dot product for type {g}"))?;
    let down =
        Kind::from_original(d).map_err(|_| format!("native experts: ggml-cpu has no dot product for type {d}"))?;
    if H % gu.block().0 != 0
        || FF % down.block().0 != 0
        || gu.activation_bytes(H).is_err()
        || down.activation_bytes(FF).is_err()
    {
        return Err("native experts: expert geometry is not whole blocks".into());
    }
    if gu.activation_bytes(H).unwrap() > 4096 || down.activation_bytes(FF).unwrap() > 1024 {
        return Err("native experts: activation larger than the pool's buffers".into());
    }
    numerical(NativeFormat::new(gu, down, H, FF))
}
pub(super) fn dot<const B: usize>(kind: Kind, row: &[u8], a: &NativeActivation<B>, width: usize) -> Result<f32> {
    a.check(kind, width)?;
    if !cpu::cpu_avx2_ok() || row.len() != kind.row_bytes(width)? || a.encoded_bytes()? > B {
        return Err(Error::Shape);
    }
    // SAFETY: actual aligned initialized NativeActivation (check() + encoded_bytes() <= B above); no externally
    // cast byte owner.
    Ok(unsafe { crate::rust_ggml::dot_raw(kind, row, width, a.raw()) })
}
pub(super) fn ggml_rows<const B: usize>(
    kind: Kind,
    weights: &[u8],
    width: usize,
    acts: &[NativeActivation<B>],
    out: &mut [f32],
) -> Result<()> {
    let stride = kind.row_bytes(width)?;
    if weights.len() % stride != 0 || out.len() != acts.len() * (weights.len() / stride) {
        return Err(Error::Shape);
    }
    let rows = weights.len() / stride;
    for (t, a) in acts.iter().enumerate() {
        for r in 0..rows {
            out[t * rows + r] = dot(kind, &weights[r * stride..(r + 1) * stride], a, width)?;
        }
    }
    Ok(())
}
/// Explicit IQ4_NL row kernel on the SAME 1024-byte HQ owners used by down.
pub(super) fn iq4nl_hq(weights: &[u8], acts: &[NativeActivation<1024>], out: &mut [f32]) -> Result<()> {
    iq4nl_check(weights, acts, out)?;
    // SAFETY (this view): check(Iq4Nl,FF) pinned n == FF == 640, so 20 Q8Zero = 680 B <= the 1024-byte, 64-aligned
    // owner.
    let aa: [&[crate::rust_types::Q8Zero]; NT] =
        std::array::from_fn(|i| unsafe { std::slice::from_raw_parts(acts[i].raw().as_ptr().cast(), FF / 32) });
    for r in 0..H {
        let values = iq4nl_row(weights, &aa, r)?;
        for t in 0..NT {
            out[t * H + r] = values[t];
        }
    }
    Ok(())
}
fn iq4nl_check(weights: &[u8], acts: &[NativeActivation<1024>], out: &[f32]) -> Result<()> {
    if !cpu::cpu_avx2_ok() || acts.len() != NT || weights.len() != H * Kind::Iq4Nl.row_bytes(FF)? || out.len() != NT * H
    {
        return Err(Error::Shape);
    }
    for a in acts {
        a.check(Kind::Iq4Nl, FF)?;
    }
    Ok(())
}
/// The IQ4_NL dots of row `r` against the NT activations.
fn iq4nl_row(weights: &[u8], aa: &[&[crate::rust_types::Q8Zero]; NT], r: usize) -> Result<[f32; NT]> {
    let stride = Kind::Iq4Nl.row_bytes(FF)?;
    let mut values = [0.0; NT];
    // SAFETY (iq4nl): the caller checked cpu_avx2_ok(); the row slice is row_bytes(FF) = 360 B = 20 blocks
    // = aa[t].len().
    unsafe {
        crate::rust_iq::iq4nl(&weights[r * stride..(r + 1) * stride], aa, &mut values, false);
    }
    Ok(values)
}
pub(super) fn elapsed(start: Instant, iterations: usize) -> f64 {
    start.elapsed().as_secs_f64() * 1e6 / iterations as f64
}
