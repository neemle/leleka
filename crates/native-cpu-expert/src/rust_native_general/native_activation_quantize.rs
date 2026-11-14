//! NativeActivation quantization and shape check, the multi-token gate/up kernel choice (gu_multi_route), and the
//! native_gu_rows / native_down_rows entry points that run an expert row by row in groups of eight tokens.

use super::{
    DotPolicy, DotRoute, EncodedRow, Error, Kind, NativeActivation, NativeFormat, Result, check_gu, check_rows,
    group_dot_bytes_policy,
};

impl<const BYTES: usize> Default for NativeActivation<BYTES> {
    fn default() -> Self {
        Self { bytes: [0; BYTES], n: 0, kind: Kind::F32 }
    }
}
impl<const BYTES: usize> NativeActivation<BYTES> {
    pub fn quantize(&mut self, kind: Kind, input: &[f32]) -> Result<()> {
        if !super::super::rust_simd::avx2_ok() {
            return Err(Error::Unsupported);
        }
        let bytes = kind.activation_bytes(input.len())?;
        if input.is_empty() || bytes > BYTES {
            return Err(Error::Shape);
        }
        // SAFETY: avx2_ok() above; `bytes == activation_bytes(len) <= BYTES`, and `self.bytes` is at offset 0 of a
        // 64-aligned repr(C) struct.
        unsafe {
            super::super::rust_ggml::quantize_raw(kind, input, &mut self.bytes[..bytes]);
        }
        self.kind = kind;
        self.n = input.len();
        Ok(())
    }
    pub fn encoded_bytes(&self) -> Result<usize> {
        self.kind.activation_bytes(self.n)
    }
    pub(in super::super) fn check(&self, kind: Kind, n: usize) -> Result<()> {
        if self.n != n || self.kind.activation_id() != kind.activation_id() {
            return Err(Error::Shape);
        }
        Ok(())
    }
    pub(in super::super) fn raw(&self) -> &[u8] {
        &self.bytes
    }
}
/// The 512-bit IQ kernel needs AVX-512 DQ; a multi-token IQ gate/up call on a CPU without it is refused.
fn check_iq512_dq(f: &NativeFormat, nt: usize, d: &super::super::rust_simd::Dispatch) -> Result<()> {
    if d.iq512
        && (nt as i32) >= d.mt_min
        && matches!(f.gu.original_id(), 16 | 17 | 18 | 21 | 22)
        && !super::super::rust_simd::dq_ok()
    {
        return Err(Error::Unsupported);
    }
    Ok(())
}
/// Gate/up rows `gr`/`ur` against every activation, eight at a time, SiLU-combined into `ff[token][r]`.
///
/// # Safety
/// avx2_ok() and (iq512 && dq_ok) checked; `gr`/`ur` are whole rows of a validated blob.
unsafe fn gate_up_row(
    f: &NativeFormat,
    (gr, ur): (&[u8], &[u8]),
    r: usize,
    act: &[&NativeActivation],
    ff: &mut [&mut [f32]],
) {
    unsafe {
        let d = super::super::rust_simd::dispatch();
        let policy = DotPolicy { route: DotRoute { d, gu: true }, nt: act.len() };
        for at in (0..act.len()).step_by(8) {
            let end = (at + 8).min(act.len());
            let chunk = &act[at..end];
            let mut g = [0.0; 8];
            let mut u = [0.0; 8];
            group_dot_policy(f.gu, gr, chunk, &mut g[..chunk.len()], policy);
            group_dot_policy(f.gu, ur, chunk, &mut u[..chunk.len()], policy);
            for t in 0..chunk.len() {
                ff[at + t][r] = super::super::rust_simd::silu(g[t], u[t]);
            }
        }
    }
}
pub fn native_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    ff: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let (r0, r1) = (rows.start, rows.end);
    f.validate()?;
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    check_gu(f, blob, act.len(), ff, (r0, r1))?;
    for a in act {
        a.check(f.gu, f.n_embd)?;
    }
    check_iq512_dq(f, act.len(), super::super::rust_simd::dispatch())?;
    for r in r0..r1 {
        let gr = &blob[r * f.gu_row..(r + 1) * f.gu_row];
        let ur = &blob[f.up_offset + r * f.gu_row..f.up_offset + (r + 1) * f.gu_row];
        // SAFETY: module header; avx2_ok() and (iq512 && dq_ok) checked above, gr/ur are whole rows of a validated
        // blob.
        unsafe {
            gate_up_row(f, (gr, ur), r, act, ff);
        }
    }
    Ok(())
}
/// Down row `row` against every hidden activation, eight at a time, into `out[token][r]`.
///
/// # Safety
/// avx2_ok() checked; `row` is a whole down row of a validated blob.
unsafe fn down_row<const BYTES: usize>(
    f: &NativeFormat,
    row: &[u8],
    r: usize,
    hq: &[&NativeActivation<BYTES>],
    out: &mut [&mut [f32]],
) {
    unsafe {
        let d = super::super::rust_simd::dispatch();
        let policy = DotPolicy { route: DotRoute { d, gu: false }, nt: hq.len() };
        for at in (0..hq.len()).step_by(8) {
            let end = (at + 8).min(hq.len());
            let chunk = &hq[at..end];
            let mut v = [0.0; 8];
            group_dot_policy(f.down, row, chunk, &mut v[..chunk.len()], policy);
            for t in 0..chunk.len() {
                out[at + t][r] = v[t];
            }
        }
    }
}
pub fn native_down_rows<const BYTES: usize>(
    f: &NativeFormat,
    blob: &[u8],
    hq: &[&NativeActivation<BYTES>],
    out: &mut [&mut [f32]],
    rows: std::ops::Range<usize>,
) -> Result<()> {
    let (r0, r1) = (rows.start, rows.end);
    f.validate()?;
    if !super::super::rust_simd::avx2_ok() {
        return Err(Error::Unsupported);
    }
    check_rows(hq.len(), out.len(), r0, r1)?;
    if blob.len() != f.bytes || r1 > f.n_embd || out.iter().any(|v| v.len() != f.n_embd) {
        return Err(Error::Shape);
    }
    for a in hq {
        a.check(f.down, f.n_ff)?;
    }
    for r in r0..r1 {
        let row = &blob[f.down_offset + r * f.down_row..f.down_offset + (r + 1) * f.down_row];
        // SAFETY: module header; avx2_ok() checked above, `row` is a whole down row of a validated blob.
        unsafe {
            down_row(f, row, r, hq, out);
        }
    }
    Ok(())
}
/// Multi-token gate/up kernel choice of native_expert.cpp native_gu_rows (`nt >= mt_min && (iq512_supported || (!cpu512
/// && iq256_supported))`): Some(true) = the 512-bit kernel, Some(false) = the 256-bit one, None = ggml's per-token dot.
/// IQ4_XS (23) has only the 256-bit kernel and takes it on an AVX2-only tree (STRA-329: this site omitted it,
/// rust_pool.rs `f.gu==23&&!d.avx512` has it since STRA-324).
pub(in super::super) fn gu_multi_route(k: i32, policy_nt: i32, d: &super::super::rust_simd::Dispatch) -> Option<bool> {
    if policy_nt < d.mt_min {
        return None;
    }
    let wide = matches!(k, 16 | 17 | 18 | 21 | 22);
    if wide && d.iq512 {
        return Some(true);
    }
    if (wide || k == 23 && !d.avx512) && d.iq256 {
        return Some(false);
    }
    None
}
// Inputs are genuine initialized banks admitted above, never external cast handles.
pub(in super::super) unsafe fn group_dot<const BYTES: usize>(
    kind: Kind,
    row: &[u8],
    act: &[&NativeActivation<BYTES>],
    out: &mut [f32],
    route: DotRoute,
) {
    unsafe {
        let mut raw: [&[u8]; 8] = [&[]; 8];
        for t in 0..act.len() {
            raw[t] = act[t].raw();
        }
        group_dot_bytes(EncodedRow { kind, bytes: row, n: act[0].n }, &raw[..act.len()], out, route)
    }
}
pub(in super::super) unsafe fn group_dot_bytes(row: EncodedRow, act: &[&[u8]], out: &mut [f32], route: DotRoute) {
    unsafe {
        group_dot_bytes_policy(row, act, out, DotPolicy { route, nt: act.len() });
    }
}
pub(super) unsafe fn group_dot_policy<const BYTES: usize>(
    kind: Kind,
    row: &[u8],
    act: &[&NativeActivation<BYTES>],
    out: &mut [f32],
    policy: DotPolicy,
) {
    unsafe {
        let mut raw: [&[u8]; 8] = [&[]; 8];
        for t in 0..act.len() {
            raw[t] = act[t].raw();
        }
        group_dot_bytes_policy(EncodedRow { kind, bytes: row, n: act[0].n }, &raw[..act.len()], out, policy)
    }
}
