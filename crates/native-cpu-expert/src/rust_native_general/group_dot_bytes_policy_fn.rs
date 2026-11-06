//! Env-selected grouped dot of one weight row, and the explicit KQ256 / IQ256 / IQ512 benchmark row entries.

#[allow(unused_imports)]
use super::*;

/// `STRATA_KQ256`, read once.
fn kq256_enabled() -> bool {
    static KQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KQ.get_or_init(|| std::env::var("STRATA_KQ256").ok().is_some_and(|s| super::super::rust_simd::atoi(&s) != 0))
}
/// True when the KQ256 kernel serves Original type `k` of a gate/up (`gu`) or down row at this policy batch size.
fn kq256_serves(k: i32, gu: bool, policy_nt: usize) -> bool {
    policy_nt >= 2 && ((gu && k == 12) || (!gu && matches!(k, 7 | 8)))
}
/// The multi-token IQ kernel (256-bit, or 512-bit when `wide`) of type `k` on Q8K activations.
unsafe fn dot_iq_multi(wide: bool, k: i32, row: &[u8], n: usize, act: &[&[u8]], out: &mut [f32]) {
    // SAFETY: the callers' contract: avx2_ok() (and avx512_ok()+dq_ok() when `wide`), Q8K activations of n / 256
    // blocks.
    unsafe {
        let a = typed_blocks::<Q8K>(act, n / 256);
        dot_iq(wide, k, row, &a[..act.len()], out);
    }
}
/// The multi-token IQ4_NL kernel on Q8_0 activations of `n / 32` blocks.
unsafe fn dot_iq4nl_multi(row: &[u8], n: usize, act: &[&[u8]], out: &mut [f32]) {
    // SAFETY: the callers' contract: avx2_ok(), Q8_0 activations of n / 32 blocks.
    unsafe {
        let a = typed_blocks::<Q8Zero>(act, n / 32);
        super::super::rust_iq::iq4nl(row, &a[..act.len()], out, false);
    }
}
pub(super) unsafe fn group_dot_bytes_policy(
    kind: Kind,
    row: &[u8],
    n: usize,
    act: &[&[u8]],
    out: &mut [f32],
    d: &super::super::rust_simd::Dispatch,
    gu: bool,
    policy_nt: usize,
) {
    unsafe {
        let k = kind.original_id();
        if kq256_enabled() && kq256_serves(k, gu, policy_nt) {
            return dot_kq(kind, row, n, act, out);
        }
        if gu && let Some(wide) = gu_multi_route(k, policy_nt as i32, d) {
            return dot_iq_multi(wide, k, row, n, act, out);
        }
        if !gu && (policy_nt as i32) >= d.mt_min && k == 20 && d.iq4nl {
            return dot_iq4nl_multi(row, n, act, out);
        }
        for t in 0..act.len() {
            out[t] = super::super::rust_ggml::dot_raw(kind, row, n, act[t]);
        }
    }
}
/// The explicit Original kq256 benchmark API is independent of its env policy.
pub fn kq_rows(
    kind: Kind,
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    if !kq_supported(kind) || !batch_shaped(act.len(), out.len(), r0, r1) {
        return Err(Error::Shape);
    }
    let stride = kind.row_bytes(width)?;
    if stride == 0 || !rows_fit(weights.len(), stride, r1, out) {
        return Err(Error::Shape);
    }
    admit_activations(act, kind, width)?;
    require_avx2()?;
    // SAFETY: module header; avx2_ok() checked above, check(kind,width) pinned every activation, row extents are
    // r*stride slices.
    unsafe {
        let job = RowsJob { kind, weights, width, stride, r0, r1, avx512: false };
        fill_kq_rows(&job, act, out);
    }
    Ok(())
}
/// The weight rows and range of an explicit single-format row entry.
struct RowsJob<'a> {
    kind: Kind,
    weights: &'a [u8],
    width: usize,
    stride: usize,
    r0: usize,
    r1: usize,
    avx512: bool,
}
impl RowsJob<'_> {
    fn row(&self, r: usize) -> &[u8] {
        &self.weights[r * self.stride..(r + 1) * self.stride]
    }
}
/// Rows `r0..r1` of the KQ256 format against every activation, eight activations at a time, into `out`.
///
/// # Safety
/// avx2_ok() holds, every activation was checked for (`kind`, `width`), `weights` holds whole rows of `stride` bytes.
unsafe fn fill_kq_rows(job: &RowsJob, act: &[&NativeActivation], out: &mut [&mut [f32]]) {
    unsafe {
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let raw = raw_views(act);
            for r in job.r0..job.r1 {
                let mut v = [0.0; 8];
                dot_kq(job.kind, job.row(r), job.width, &raw[..act.len()], &mut v[..act.len()]);
                store_column(out, base, r, &v[..act.len()]);
            }
        }
    }
}
/// Explicit Original IQ256/IQ512 benchmark entry, independent of MT/env policy.
pub fn iq_rows(
    kind: Kind,
    weights: &[u8],
    width: usize,
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
    avx512: bool,
) -> Result<()> {
    if !iq_supported(kind) || width == 0 || !batch_shaped(act.len(), out.len(), r0, r1) {
        return Err(Error::Shape);
    }
    let stride = kind.row_bytes(width)?;
    if !rows_fit(weights.len(), stride, r1, out) {
        return Err(Error::Shape);
    }
    admit_activations(act, kind, width)?;
    require_iq_cpu(avx512)?;
    // SAFETY: module header; avx2_ok() (and avx512_ok()+dq_ok() when `avx512`) checked above; width % 256 == 0 via
    // row_bytes().
    unsafe {
        let job = RowsJob { kind, weights, width, stride, r0, r1, avx512 };
        fill_iq_rows(&job, act, out);
    }
    Ok(())
}
/// Rows `r0..r1` of the IQ format against every activation, eight activations at a time, into `out`.
///
/// # Safety
/// The CPU gates of `dot_iq` hold for `job.avx512`, every activation was checked for (`kind`, `width`), and
/// `width % 256 == 0`.
unsafe fn fill_iq_rows(job: &RowsJob, act: &[&NativeActivation], out: &mut [&mut [f32]]) {
    unsafe {
        let id = job.kind.original_id();
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let a = typed_blocks_of::<Q8K, 4096>(act, job.width / 256);
            for r in job.r0..job.r1 {
                let mut v = [0.0; 8];
                dot_iq(job.avx512, id, job.row(r), &a[..act.len()], &mut v[..act.len()]);
                store_column(out, base, r, &v[..act.len()]);
            }
        }
    }
}
pub fn iq_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
    avx512: bool,
) -> Result<()> {
    f.validate()?;
    if !iq_supported(f.gu) || !gu_shaped(f, blob, act.len(), out, r0, r1) {
        return Err(Error::Shape);
    }
    admit_activations(act, f.gu, f.n_embd)?;
    require_iq_cpu(avx512)?;
    // SAFETY: module header; gates checked above; f.validate() pinned n_embd % 256 == 0 for these kinds.
    unsafe {
        fill_iq_gu_rows(f, blob, act, out, (r0, r1), avx512);
    }
    Ok(())
}
/// Rows `r0..r1` of the IQ gate/up pair, `silu(gate) * up`, against every activation, eight at a time, into `out`.
///
/// # Safety
/// The CPU gates of `dot_iq` hold for `avx512`, every activation was checked for (`f.gu`, `f.n_embd`), `f` is
/// validated and `blob` matches it.
unsafe fn fill_iq_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    out: &mut [&mut [f32]],
    rows: (usize, usize),
    avx512: bool,
) {
    unsafe {
        let id = f.gu.original_id();
        for base in (0..act.len()).step_by(8) {
            let act = &act[base..(base + 8).min(act.len())];
            let a = typed_blocks_of::<Q8K, 4096>(act, f.n_embd / 256);
            for r in rows.0..rows.1 {
                let (mut gv, mut uv) = ([0.0; 8], [0.0; 8]);
                dot_iq(avx512, id, gate_bytes(f, blob, r), &a[..act.len()], &mut gv[..act.len()]);
                dot_iq(avx512, id, up_bytes(f, blob, r), &a[..act.len()], &mut uv[..act.len()]);
                store_silu_column(out, base, r, &gv[..act.len()], &uv[..act.len()]);
            }
        }
    }
}
