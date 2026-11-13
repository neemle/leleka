//! STRA-338 size4: the body of `Shared::execute`, split by phase (prefault, gate/up, down).

use super::super::rust_simd::Dispatch;
use super::super::rust_types::{NativeHidden, Q8Zero};
use super::super::{rust_iq, rust_q2};
use super::{ActQ, Batch, FF, H, Job, MAX_ROWS, NativeAct, NativeFmt, Shared, SplitBuf, dispatch, silu};

/// One claimed row interval `[r0, r1)` of expert `e` of the published batch.
struct Span<'a> {
    j: Job,
    f: NativeFmt,
    gate: &'a [u8],
    up: &'a [u8],
    down: &'a [u8],
    slot: *mut SplitBuf,
    nr: usize,
    r0: usize,
    r1: usize,
}

/// The multi-token IQ kernel family for a gate/up kind (decided once per row, as the open-coded chain was).
enum IqPath {
    Multi512,
    Multi256,
    Single,
}

fn iq_path(gu: i32, nr: usize, d: &Dispatch) -> IqPath {
    let multi = (nr as i32) >= d.mt_min;
    let family = matches!(gu, 16 | 17 | 18 | 21 | 22);
    if multi && family && d.iq512 {
        IqPath::Multi512
    } else if multi && (family || gu == 23 && !d.avx512) && d.iq256 {
        IqPath::Multi256
    } else {
        IqPath::Single
    }
}

/// Q2 dot of one weight row against the activations (AVX-512 or AVX2 path).
///
/// # Safety
/// As `rust_q2::dot256/dot512`: `row.len() <= 720`, `a.len() <= 8`, `r.len() == a.len()`.
unsafe fn q2_dot(row: &[u8], a: &[&ActQ], r: &mut [f32]) {
    unsafe {
        if dispatch().avx512 {
            rust_q2::dot512(row, a, r);
        } else {
            rust_q2::dot256(row, a, r);
        }
    }
}

impl Shared {
    /// # Safety
    /// The caller holds a successful epoch-tagged claim of task `i` (so `batch` is published and immutable, and every
    /// gate/up/down/activation/output pointer in `batch.jobs[..count]` is live until the done+parked barriers). Task
    /// `i` owns the row interval `[rows*i/tasks, rows*(i+1)/tasks)`; `rows == count*per` so `at/per < count` for every
    /// row.
    pub(super) unsafe fn execute(&self, i: usize) {
        unsafe {
            let b = &*self.batch.get();
            let per = match b.mode {
                5 => FF,
                6 => H,
                _ => 2 * FF + H,
            };
            let mut at = b.rows * i / b.tasks;
            let end = b.rows * (i + 1) / b.tasks;
            while at < end {
                let e = at / per;
                debug_assert!(e < b.count);
                let r0 = at % per;
                let r1 = per.min(r0 + end - at);
                let sp = self.span(b, e, r0, r1);
                match b.mode {
                    7 => prefault_span(&sp),
                    5 => gate_up_span(&sp),
                    _ => down_span(&sp),
                }
                at += r1 - r0;
            }
        }
    }

    /// # Safety
    /// As `execute`: `e < b.count` and the claim covers rows `r0..r1` of expert `e`.
    unsafe fn span<'a>(&self, b: &'a Batch, e: usize, r0: usize, r1: usize) -> Span<'a> {
        unsafe {
            let j = b.jobs[e];
            let f = b.format;
            Span {
                j,
                f,
                gate: std::slice::from_raw_parts(j.gate, f.up_off),
                up: std::slice::from_raw_parts(j.up, f.up_off),
                down: std::slice::from_raw_parts(j.down, f.bytes - f.down_off),
                slot: self.split[e].get(),
                nr: j.rows as usize,
                r0,
                r1,
            }
        }
    }
}

/// Prefault: read the first and the last byte of every encoded row (rows are contiguous, so every page).
///
/// # Safety
/// As `Shared::execute` for the claimed span.
unsafe fn prefault_span(sp: &Span) {
    unsafe {
        let f = &sp.f;
        for r in sp.r0..sp.r1 {
            let row = if r < FF {
                &sp.gate[r * f.gu_row..(r + 1) * f.gu_row]
            } else if r < 2 * FF {
                &sp.up[(r - FF) * f.gu_row..(r - FF + 1) * f.gu_row]
            } else {
                &sp.down[(r - 2 * FF) * f.down_row..(r - 2 * FF + 1) * f.down_row]
            };
            std::ptr::read_volatile(row.as_ptr());
            std::ptr::read_volatile(row.as_ptr().add(row.len() - 1));
        }
    }
}

/// Mode 5: gate and up rows, fused with the SiLU product into the split `ff` buffer.
///
/// # Safety
/// As `Shared::execute` for the claimed span.
unsafe fn gate_up_span(sp: &Span) {
    unsafe {
        let f = &sp.f;
        let nr = sp.nr;
        let mut g = [0.0f32; MAX_ROWS];
        let mut u = [0.0f32; MAX_ROWS];
        for r in sp.r0..sp.r1 {
            let gr = &sp.gate[r * f.gu_row..(r + 1) * f.gu_row];
            let ur = &sp.up[r * f.gu_row..(r + 1) * f.gu_row];
            if f.gu == 42 {
                q2_gate_up(sp, gr, ur, &mut g, &mut u);
            } else {
                iq_gate_up(sp, gr, ur, &mut g, &mut u);
            }
            let dst = std::ptr::addr_of_mut!((*sp.slot).ff).cast::<f32>();
            for t in 0..nr {
                dst.add(t * FF + r).write(silu(g[t], u[t]));
            }
        }
    }
}

/// # Safety
/// As `gate_up_span`, for one gate/up row pair.
unsafe fn q2_gate_up(sp: &Span, gr: &[u8], ur: &[u8], g: &mut [f32; MAX_ROWS], u: &mut [f32; MAX_ROWS]) {
    unsafe {
        let nr = sp.nr;
        let mut aa = [&*sp.j.act[0]; MAX_ROWS];
        for t in 0..nr {
            aa[t] = &*sp.j.act[t];
        }
        q2_dot(gr, &aa[..nr], &mut g[..nr]);
        q2_dot(ur, &aa[..nr], &mut u[..nr]);
    }
}

/// # Safety
/// As `gate_up_span`, for one gate/up row pair.
unsafe fn iq_gate_up(sp: &Span, gr: &[u8], ur: &[u8], g: &mut [f32; MAX_ROWS], u: &mut [f32; MAX_ROWS]) {
    unsafe {
        let (nr, gu) = (sp.nr, sp.f.gu);
        let mut yy = [(&*sp.j.nact[0].cast::<NativeAct>()).q.as_slice(); MAX_ROWS];
        for t in 0..nr {
            yy[t] = (&*sp.j.nact[t].cast::<NativeAct>()).q.as_slice();
        }
        match iq_path(gu, nr, dispatch()) {
            IqPath::Multi512 => {
                rust_iq::dot_multi512(gu, gr, &yy[..nr], &mut g[..nr]);
                rust_iq::dot_multi512(gu, ur, &yy[..nr], &mut u[..nr]);
            }
            IqPath::Multi256 => {
                rust_iq::dot_multi256(gu, gr, &yy[..nr], &mut g[..nr]);
                rust_iq::dot_multi256(gu, ur, &yy[..nr], &mut u[..nr]);
            }
            IqPath::Single => {
                for t in 0..nr {
                    g[t] = rust_iq::dot_single(gu, gr, yy[t]);
                    u[t] = rust_iq::dot_single(gu, ur, yy[t]);
                }
            }
        }
    }
}

/// Mode 6: down rows against the requantized split activations, written straight to the job outputs.
///
/// # Safety
/// As `Shared::execute` for the claimed span.
unsafe fn down_span(sp: &Span) {
    unsafe {
        let f = &sp.f;
        let nr = sp.nr;
        let mut g = [0.0f32; MAX_ROWS];
        for r in sp.r0..sp.r1 {
            let row = &sp.down[r * f.down_row..(r + 1) * f.down_row];
            if f.down == 42 {
                q2_down(sp, row, &mut g);
            } else {
                iq_down(sp, row, &mut g);
            }
            for t in 0..nr {
                sp.j.output[t].add(r).write(g[t]);
            }
        }
    }
}

/// # Safety
/// As `down_span`, for one down row.
unsafe fn q2_down(sp: &Span, row: &[u8], g: &mut [f32; MAX_ROWS]) {
    unsafe {
        let nr = sp.nr;
        let base = std::ptr::addr_of!((*sp.slot).a2).cast::<ActQ>();
        let mut aa = [&*base; MAX_ROWS];
        for t in 0..nr {
            aa[t] = &*base.add(t);
        }
        q2_dot(row, &aa[..nr], &mut g[..nr]);
    }
}

/// # Safety
/// As `down_span`, for one down row.
unsafe fn iq_down(sp: &Span, row: &[u8], g: &mut [f32; MAX_ROWS]) {
    unsafe {
        let nr = sp.nr;
        let base = std::ptr::addr_of!((*sp.slot).hq).cast::<NativeHidden>();
        let empty: &[Q8Zero] = &[];
        let mut yy = [empty; MAX_ROWS];
        for t in 0..nr {
            yy[t] = &(*base.add(t)).q;
        }
        let d = dispatch();
        let single = (nr as i32) < d.mt_min || !d.iq4nl;
        rust_iq::iq4nl(row, &yy[..nr], &mut g[..nr], single);
    }
}
