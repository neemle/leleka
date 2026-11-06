//! NativeActivation (default, quantize, check), the native gate/up and down row entries and the grouped dot wrappers.

#[allow(unused_imports)]
use super::*;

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
pub fn native_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    ff: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    f.validate()?;
    require_avx2()?;
    if !gu_shaped(f, blob, act.len(), ff, r0, r1) {
        return Err(Error::Shape);
    }
    admit_activations(act, f.gu, f.n_embd)?;
    let d = super::super::rust_simd::dispatch();
    if iq512_lacks_dq(f.gu, act.len(), d) {
        return Err(Error::Unsupported);
    }
    // SAFETY: module header; avx2_ok() and (iq512 && dq_ok) checked above, gr/ur are whole rows of a validated blob.
    unsafe {
        fill_gu_rows(f, blob, act, ff, (r0, r1), d);
    }
    Ok(())
}
/// Rows `r0..r1` of the gate/up pair, `silu(gate) * up`, against every activation, eight at a time, into `ff`.
///
/// # Safety
/// avx2_ok() holds (and dq_ok() where the 512-bit IQ kernel is selected), `f` is validated and `blob` matches it.
unsafe fn fill_gu_rows(
    f: &NativeFormat,
    blob: &[u8],
    act: &[&NativeActivation],
    ff: &mut [&mut [f32]],
    rows: (usize, usize),
    d: &super::super::rust_simd::Dispatch,
) {
    unsafe {
        for r in rows.0..rows.1 {
            let (gr, ur) = (gate_bytes(f, blob, r), up_bytes(f, blob, r));
            for at in (0..act.len()).step_by(8) {
                let chunk = &act[at..(at + 8).min(act.len())];
                let (mut g, mut u) = ([0.0; 8], [0.0; 8]);
                group_dot_policy(f.gu, gr, chunk, &mut g[..chunk.len()], d, true, act.len());
                group_dot_policy(f.gu, ur, chunk, &mut u[..chunk.len()], d, true, act.len());
                store_silu_column(ff, at, r, &g[..chunk.len()], &u[..chunk.len()]);
            }
        }
    }
}
pub fn native_down_rows<const BYTES: usize>(
    f: &NativeFormat,
    blob: &[u8],
    hq: &[&NativeActivation<BYTES>],
    out: &mut [&mut [f32]],
    r0: usize,
    r1: usize,
) -> Result<()> {
    f.validate()?;
    require_avx2()?;
    if !down_shaped(f, blob, hq.len(), out, r0, r1) {
        return Err(Error::Shape);
    }
    admit_activations(hq, f.down, f.n_ff)?;
    let d = super::super::rust_simd::dispatch();
    // SAFETY: module header; avx2_ok() checked above, `row` is a whole down row of a validated blob.
    unsafe {
        fill_down_rows(f, blob, hq, out, (r0, r1), d);
    }
    Ok(())
}
/// Rows `r0..r1` of the down projection against every activation, eight at a time, into `out`.
///
/// # Safety
/// avx2_ok() holds, `f` is validated and `blob` matches it.
unsafe fn fill_down_rows<const BYTES: usize>(
    f: &NativeFormat,
    blob: &[u8],
    hq: &[&NativeActivation<BYTES>],
    out: &mut [&mut [f32]],
    rows: (usize, usize),
    d: &super::super::rust_simd::Dispatch,
) {
    unsafe {
        for r in rows.0..rows.1 {
            let row = &blob[f.down_offset + r * f.down_row..f.down_offset + (r + 1) * f.down_row];
            for at in (0..hq.len()).step_by(8) {
                let chunk = &hq[at..(at + 8).min(hq.len())];
                let mut v = [0.0; 8];
                group_dot_policy(f.down, row, chunk, &mut v[..chunk.len()], d, false, hq.len());
                store_column(out, at, r, &v[..chunk.len()]);
            }
        }
    }
}
/// Multi-token gate/up kernel choice of native_expert.cpp native_gu_rows
/// (`nt >= mt_min && (iq512_supported || (!cpu512 && iq256_supported))`):
/// Some(true) = the 512-bit kernel, Some(false) = the 256-bit one, None = ggml's per-token dot. IQ4_XS (23) has only
/// the 256-bit kernel and takes it on an AVX2-only tree (STRA-329: this site omitted it, rust_pool.rs
/// `f.gu==23&&!d.avx512` has it since STRA-324).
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
    d: &super::super::rust_simd::Dispatch,
    gu: bool,
) {
    unsafe {
        let raw = raw_views(act);
        group_dot_bytes(kind, row, act[0].n, &raw[..act.len()], out, d, gu)
    }
}
pub(in super::super) unsafe fn group_dot_bytes(
    kind: Kind,
    row: &[u8],
    n: usize,
    act: &[&[u8]],
    out: &mut [f32],
    d: &super::super::rust_simd::Dispatch,
    gu: bool,
) {
    unsafe {
        group_dot_bytes_policy(kind, row, n, act, out, d, gu, act.len());
    }
}
pub(super) unsafe fn group_dot_policy<const BYTES: usize>(
    kind: Kind,
    row: &[u8],
    act: &[&NativeActivation<BYTES>],
    out: &mut [f32],
    d: &super::super::rust_simd::Dispatch,
    gu: bool,
    policy_nt: usize,
) {
    unsafe {
        let raw = raw_views(act);
        group_dot_bytes_policy(kind, row, act[0].n, &raw[..act.len()], out, d, gu, policy_nt)
    }
}
