//! Kernel routing of a native expert row against up to eight activations (K-quant 256-bit env policy, IQ multi-token,
//! IQ4_NL, generic dot) plus the explicit kq_rows, iq_rows and iq_gu_rows benchmark entries and their admission checks.

use super::{Error, Kind, NativeActivation, NativeFormat, Q8K, Q8One, Q8Zero, Result, gu_multi_route};

/// Reinterpret the raw bytes of up to eight activations as `blocks` blocks of `T` each.
///
/// # Safety
/// Every activation holds at least `blocks` initialized, suitably aligned blocks of `T` (module header).
pub(super) unsafe fn typed_bytes<'a, T>(act: &[&'a [u8]], blocks: usize) -> [&'a [T]; 8] {
    let mut a: [&[T]; 8] = [&[]; 8];
    for t in 0..act.len() {
        a[t] = unsafe { std::slice::from_raw_parts(act[t].as_ptr().cast(), blocks) };
    }
    a
}
/// `typed_bytes` over native activations.
///
/// # Safety
/// As `typed_bytes`; `check(kind, n)` pinned the activations' encoding class and length.
pub(super) unsafe fn typed<'a, T, const BYTES: usize>(
    act: &[&'a NativeActivation<BYTES>],
    blocks: usize,
) -> [&'a [T]; 8] {
    let mut a: [&[T]; 8] = [&[]; 8];
    for t in 0..act.len() {
        a[t] = unsafe { std::slice::from_raw_parts(act[t].raw().as_ptr().cast(), blocks) };
    }
    a
}
/// One row of a Q4_K / Q5 one-block / Q8 zero-block kind against up to eight native activations.
///
/// # Safety
/// avx2_ok(); `check(kind, width)` pinned every activation; `row` is one whole encoded row of `width` weights.
pub(super) unsafe fn kq_dot(kind: Kind, row: &[u8], act: &[&NativeActivation], width: usize, out: &mut [f32]) {
    unsafe {
        let n = act.len();
        match kind {
            Kind::Q4K => super::super::rust_kq::q4_k_dot(row, &typed::<Q8K, 4096>(act, width / 256)[..n], out),
            Kind::Q5One => super::super::rust_kq::q5_one_dot(row, &typed::<Q8One, 4096>(act, width / 32)[..n], out),
            Kind::Q8Zero => super::super::rust_kq::q8_zero_dot(row, &typed::<Q8Zero, 4096>(act, width / 32)[..n], out),
            _ => unreachable!(),
        }
    }
}
/// `STRATA_KQ256`: route multi-token Q4_K / Q5 / Q8 rows through the 256-bit kq kernels.
fn kq256_enabled() -> bool {
    static KQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KQ.get_or_init(|| {
        crate::settings::var("STRATA_KQ256").ok().is_some_and(|s| super::super::rust_simd::atoi(&s) != 0)
    })
}
/// The kq kernel a multi-token row of original kind `k` takes under the env policy (gate/up Q4_K, down Q5/Q8).
fn kq_route(k: i32, gu: bool, policy_nt: usize) -> bool {
    kq256_enabled() && policy_nt >= 2 && ((gu && k == 12) || (!gu && matches!(k, 7 | 8)))
}
/// The kq dot of one row against `act` byte activations of `n` weights (kinds 12, 7, 8).
///
/// # Safety
/// As `group_dot_bytes_policy`.
unsafe fn kq_bytes_dot(k: i32, row: &[u8], n: usize, act: &[&[u8]], out: &mut [f32]) {
    unsafe {
        let nt = act.len();
        match k {
            12 => super::super::rust_kq::q4_k_dot(row, &typed_bytes::<Q8K>(act, n / 256)[..nt], out),
            7 => super::super::rust_kq::q5_one_dot(row, &typed_bytes::<Q8One>(act, n / 32)[..nt], out),
            _ => super::super::rust_kq::q8_zero_dot(row, &typed_bytes::<Q8Zero>(act, n / 32)[..nt], out),
        }
    }
}
/// One encoded weight row of `n` weights.
#[derive(Clone, Copy)]
pub(in super::super) struct EncodedRow<'a> {
    pub(in super::super) kind: Kind,
    pub(in super::super) bytes: &'a [u8],
    pub(in super::super) n: usize,
}
/// The CPU dispatch table and the role (gate/up or down) that pick the kernel of a dot.
#[derive(Clone, Copy)]
pub(in super::super) struct DotRoute<'a> {
    pub(in super::super) d: &'a super::super::rust_simd::Dispatch,
    pub(in super::super) gu: bool,
}
/// A route and the token count its multi-token policy is decided on (it can exceed the chunk handled).
#[derive(Clone, Copy)]
pub(in super::super) struct DotPolicy<'a> {
    pub(in super::super) route: DotRoute<'a>,
    pub(in super::super) nt: usize,
}
pub(super) unsafe fn group_dot_bytes_policy(row: EncodedRow, act: &[&[u8]], out: &mut [f32], policy: DotPolicy) {
    let EncodedRow { kind, bytes: row, n } = row;
    let DotPolicy { route: DotRoute { d, gu }, nt: policy_nt } = policy;
    unsafe {
        let nt = act.len();
        let k = kind.original_id();
        if kq_route(k, gu, policy_nt) {
            kq_bytes_dot(k, row, n, act, out);
            return;
        }
        if gu && let Some(wide) = gu_multi_route(k, policy_nt as i32, d) {
            iq_multi(wide, k, row, &typed_bytes::<Q8K>(act, n / 256)[..nt], out);
            return;
        }
        if !gu && (policy_nt as i32) >= d.mt_min && k == 20 && d.iq4nl {
            super::super::rust_iq::iq4nl(row, &typed_bytes::<Q8Zero>(act, n / 32)[..nt], out, false);
            return;
        }
        for t in 0..nt {
            out[t] = super::super::rust_ggml::dot_raw(kind, row, n, act[t]);
        }
    }
}
/// Shape checks shared by the explicit row APIs: positive count within `i32`, one output per activation, `r0 <= r1`.
pub(super) fn check_rows(act: usize, out: usize, r0: usize, r1: usize) -> Result<()> {
    if act == 0 || act > i32::MAX as usize || act != out || r0 > r1 {
        return Err(Error::Shape);
    }
    Ok(())
}
/// Row stride of `kind` at `width`, and the extent checks of a weights buffer holding whole rows with outputs per row.
pub(super) fn check_weights(kind: Kind, width: usize, weights: &[u8], out: &[&mut [f32]], r1: usize) -> Result<usize> {
    let stride = kind.row_bytes(width)?;
    if stride == 0
        || weights.len() % stride != 0
        || r1 > weights.len() / stride
        || out.iter().any(|o| o.len() != weights.len() / stride)
    {
        return Err(Error::Shape);
    }
    Ok(stride)
}
/// Store the `v.len()` row results of the chunk starting at token `base` into `out[token][r]`.
pub(super) fn store(out: &mut [&mut [f32]], base: usize, r: usize, v: &[f32]) {
    for (t, x) in v.iter().enumerate() {
        out[base + t][r] = *x;
    }
}
/// Admission of the explicit kq256 row API (shapes, activations, CPU); returns the row stride.
fn admit_kq(
    matrix: EncodedRows,
    act: &[&NativeActivation],
    out: &[&mut [f32]],
    (r0, r1): (usize, usize),
) -> Result<usize> {
    let EncodedRows { kind, weights, width } = matrix;
    if !matches!(kind, Kind::Q4K | Kind::Q5One | Kind::Q8Zero) {
        return Err(Error::Shape);
    }
    check_rows(act.len(), out.len(), r0, r1)?;
    let stride = check_weights(kind, width, weights, out, r1)?;
    for a in act {
        a.check(kind, width)?;
    }
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    Ok(stride)
}
/// A matrix of whole encoded rows of `width` weights each, all of one kind.
#[derive(Clone, Copy)]
pub struct EncodedRows<'a> {
    pub kind: Kind,
    pub weights: &'a [u8],
    pub width: usize,
}
/// The explicit Original kq256 benchmark API is independent of its env policy.
pub fn kq_rows(
    matrix: EncodedRows,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let EncodedRows { kind, weights, width } = matrix;
    let (r0, r1) = (rows.start, rows.end);
    let stride = admit_kq(matrix, act, out, (r0, r1))?;
    for base in (0..act.len()).step_by(8) {
        let act = &act[base..(base + 8).min(act.len())];
        for r in r0..r1 {
            let mut v = [0.0; 8];
            // SAFETY: module header; avx2_ok() checked in admit_kq, check(kind,width) pinned every activation, row
            // extents are r*stride slices.
            unsafe { kq_dot(kind, &weights[r * stride..(r + 1) * stride], act, width, &mut v[..act.len()]) };
            store(out, base, r, &v[..act.len()]);
        }
    }
    Ok(())
}

/// The CPU gates of the explicit IQ256/IQ512 entries: AVX2, and AVX-512 F/DQ when `avx512` is requested.
pub(super) fn check_iq_cpu(avx512: bool) -> Result<()> {
    if !super::super::rust_simd::avx2_ok()
        || avx512 && (!super::super::rust_simd::avx512_ok() || !super::super::rust_simd::dq_ok())
    {
        return Err(Error::Unsupported);
    }
    Ok(())
}
/// One IQ row against up to eight Q8K activations with the 512-bit or the 256-bit multi-token kernel.
///
/// # Safety
/// The matching CPU gate (`check_iq_cpu`) passed; `row` is one whole encoded row of kind `id`.
pub(super) unsafe fn iq_multi(avx512: bool, id: i32, row: &[u8], a: &[&[Q8K]], out: &mut [f32]) {
    unsafe {
        if avx512 {
            super::super::rust_iq::dot_multi512(id, row, a, out);
        } else {
            super::super::rust_iq::dot_multi256(id, row, a, out);
        }
    }
}
/// Admission of the explicit IQ256/IQ512 row API (shapes, activations, CPU); returns the row stride.
fn admit_iq(
    matrix: EncodedRows,
    act: &[&NativeActivation],
    out: &[&mut [f32]],
    (r0, r1, avx512): (usize, usize, bool),
) -> Result<usize> {
    let EncodedRows { kind, weights, width } = matrix;
    if !matches!(kind.original_id(), 16 | 17 | 18 | 21 | 22) || width == 0 {
        return Err(Error::Shape);
    }
    check_rows(act.len(), out.len(), r0, r1)?;
    let stride = check_weights(kind, width, weights, out, r1)?;
    for a in act {
        a.check(kind, width)?;
    }
    check_iq_cpu(avx512)?;
    Ok(stride)
}
/// Explicit Original IQ256/IQ512 benchmark entry, independent of MT/env policy.
pub fn iq_rows(
    matrix: EncodedRows,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
    avx512: bool,
) -> Result<()> {
    let EncodedRows { kind, weights, width } = matrix;
    let (r0, r1) = (rows.start, rows.end);
    let stride = admit_iq(matrix, act, out, (r0, r1, avx512))?;
    for base in (0..act.len()).step_by(8) {
        let act = &act[base..(base + 8).min(act.len())];
        // SAFETY: module header; avx2_ok() (and avx512_ok()+dq_ok() when `avx512`) checked in admit_iq; width % 256
        // == 0 via row_bytes().
        let a = unsafe { typed::<Q8K, 4096>(act, width / 256) };
        for r in r0..r1 {
            let mut v = [0.0; 8];
            let row = &weights[r * stride..(r + 1) * stride];
            // SAFETY: as above; `row` is one whole encoded row.
            unsafe { iq_multi(avx512, kind.original_id(), row, &a[..act.len()], &mut v[..act.len()]) };
            store(out, base, r, &v[..act.len()]);
        }
    }
    Ok(())
}
/// Shape checks of a gate/up blob with `ff` outputs of `n_ff` floats each.
pub(super) fn check_gu(
    f: &NativeFormat,
    blob: &[u8],
    act: usize,
    out: &[&mut [f32]],
    (r0, r1): (usize, usize),
) -> Result<()> {
    check_rows(act, out.len(), r0, r1)?;
    if blob.len() != f.bytes || r1 > f.n_ff || out.iter().any(|v| v.len() != f.n_ff) {
        return Err(Error::Shape);
    }
    Ok(())
}
/// Admission of the explicit IQ gate/up row API (shapes, activations, CPU).
fn admit_iq_gu(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &[&mut [f32]],
    (r0, r1, avx512): (usize, usize, bool),
) -> Result<()> {
    f.validate()?;
    if !matches!(f.gu.original_id(), 16 | 17 | 18 | 21 | 22) {
        return Err(Error::Shape);
    }
    check_gu(f, blob, act.len(), out, (r0, r1))?;
    for a in act {
        a.check(f.gu, f.n_embd)?;
    }
    check_iq_cpu(avx512)
}
/// SiLU(gate, up) of gate/up row `r` for the chunk's tokens, stored to `out[base + t][r]`.
///
/// # Safety
/// The IQ CPU gates passed; `a` holds the chunk's Q8K activations of `n_embd` weights.
unsafe fn iq_gu_row(
    (avx512, f, blob): (bool, &NativeFormat, &[u8]),
    a: &[&[Q8K]],
    (base, r): (usize, usize),
    out: &mut [&mut [f32]],
) {
    unsafe {
        let id = f.gu.original_id();
        let g = &blob[r * f.gu_row..(r + 1) * f.gu_row];
        let u = &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row];
        let mut gv = [0.0; 8];
        let mut uv = gv;
        iq_multi(avx512, id, g, a, &mut gv[..a.len()]);
        iq_multi(avx512, id, u, a, &mut uv[..a.len()]);
        for t in 0..a.len() {
            out[base + t][r] = super::super::rust_simd::silu(gv[t], uv[t]);
        }
    }
}
/// The gate/up blob of one expert and the format that describes it.
#[derive(Clone, Copy)]
pub struct GateUpBlob<'a> {
    pub format: &'a NativeFormat,
    pub bytes: &'a [u8],
}
pub fn iq_gu_rows(
    blob: GateUpBlob,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
    avx512: bool,
) -> Result<()> {
    let GateUpBlob { format: f, bytes: blob } = blob;
    let (r0, r1) = (rows.start, rows.end);
    admit_iq_gu(f, blob, act, out, (r0, r1, avx512))?;
    for base in (0..act.len()).step_by(8) {
        let act = &act[base..(base + 8).min(act.len())];
        // SAFETY: module header; gates checked in admit_iq_gu; f.validate() pinned n_embd % 256 == 0 for these kinds.
        unsafe {
            let a = typed::<Q8K, 4096>(act, f.n_embd / 256);
            for r in r0..r1 {
                iq_gu_row((avx512, f, blob), &a[..act.len()], (base, r), out);
            }
        }
    }
    Ok(())
}
