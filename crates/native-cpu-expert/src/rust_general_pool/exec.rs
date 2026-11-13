//! STRA-338 size4: the body of `Shared::execute`, split by mode (whole expert, legacy planar spans, native rows).

use super::super::rust_ggml::Kind;
use super::super::rust_types::ActQ;
use super::super::{rust_legacy, rust_native_general, rust_q2, rust_simd};
use super::{Batch, FF, H, Job, NativeFormat, PlanarActivation, Shared, Split};

/// One claimed row interval of one expert of the published batch.
struct Span<'a> {
    b: &'a Batch,
    j: Job,
    s: *mut Split,
    ff_ptr: *mut f32,
    a2_ptr: *const PlanarActivation,
    blob: &'a [u8],
    n: usize,
    r0: usize,
    r1: usize,
}

/// First and one-past-last row (or whole-expert unit) of task `i`.
fn task_range(b: &Batch, i: usize, per: usize) -> (usize, usize) {
    if b.mode <= 2 {
        let e = i / b.parts;
        let p = i % b.parts;
        (e * per + per * p / b.parts, e * per + per * (p + 1) / b.parts)
    } else {
        (b.rows * i / b.tasks, b.rows * (i + 1) / b.tasks)
    }
}

/// Q2 dot of one weight row against `a.len()` activations (AVX-512 or AVX2 path).
///
/// # Safety
/// As `rust_q2::dot256/dot512`: `row.len() <= 720`, `a.len() <= 8`, `r.len() == a.len()`.
unsafe fn q2_dot(row: &[u8], a: &[&ActQ], r: &mut [f32]) {
    unsafe {
        if rust_simd::dispatch().avx512 {
            rust_q2::dot512(row, a, r);
        } else {
            rust_q2::dot256(row, a, r);
        }
    }
}

impl Shared {
    /// # Safety
    /// The caller holds a successful epoch-tagged claim of task `i` (or is the host running the single-worker path
    /// with all workers parked) and `id` is its exclusive scratch index. `batch.jobs[..]` pointers are live until
    /// the done+parked barriers. Modes 1/2 are only reached with `nt == 1` jobs; modes 0/3..6 bound `nt <= 8` and
    /// rows by FF/H.
    pub(super) unsafe fn execute(&self, i: usize, id: usize) {
        unsafe {
            let b = &*self.batch.get();
            if b.mode == 0 {
                self.execute_whole(b, i, id);
                return;
            }
            let per = if b.mode == 1 || b.mode == 3 || b.mode == 5 { FF } else { H };
            let (mut at, end) = task_range(b, i, per);
            while at < end {
                let e = at / per;
                let r0 = at % per;
                let r1 = per.min(r0 + end - at);
                let sp = self.span(b, e, r0, r1);
                if b.mode <= 4 {
                    legacy_span(&sp);
                } else {
                    native_span(&sp);
                }
                at += r1 - r0;
            }
        }
    }

    /// # Safety
    /// As `execute` for mode 0 (one whole expert per task, `id` an exclusive scratch index).
    unsafe fn execute_whole(&self, b: &Batch, i: usize, id: usize) {
        unsafe {
            let j = b.jobs[i];
            let a = &*j.a[0];
            let out = std::slice::from_raw_parts_mut(j.out[0], H);
            rust_legacy::whole_single(std::slice::from_raw_parts(j.blob, j.len), a, out, &mut *self.scratch[id].get());
        }
    }

    /// # Safety
    /// As `execute`: `e` indexes a live job of the published batch and the claim covers rows `r0..r1` of it.
    unsafe fn span<'a>(&'a self, b: &'a Batch, e: usize, r0: usize, r1: usize) -> Span<'a> {
        unsafe {
            let j = b.jobs[e];
            let s = self.split[e].get();
            let (ff_ptr, a2_ptr) = if b.mode <= 2 {
                let z = self.single[e].get();
                (std::ptr::addr_of_mut!((*z).ff).cast::<f32>(), std::ptr::addr_of!((*z).a2))
            } else {
                (std::ptr::addr_of_mut!((*s).ff).cast::<f32>(), std::ptr::addr_of!((*s).a2).cast::<PlanarActivation>())
            };
            let blob = std::slice::from_raw_parts(j.blob, j.len);
            Span { b, j, s, ff_ptr, a2_ptr, blob, n: j.nt, r0, r1 }
        }
    }
}

/// Modes 1..4: planar gate/up (1, 3) or down (2, 4) rows of the legacy layout.
///
/// # Safety
/// As `Shared::execute` for the claimed span.
unsafe fn legacy_span(sp: &Span) {
    unsafe {
        let n = sp.n;
        let gate = sp.b.mode == 1 || sp.b.mode == 3;
        let a0 = if gate { sp.j.a[0] } else { sp.a2_ptr };
        let mut a = [&*a0; 8];
        for t in 0..n {
            a[t] = if gate { &*sp.j.a[t] } else { &*sp.a2_ptr.add(t) };
        }
        if gate {
            rust_legacy::gate_each(sp.blob, &a[..n], sp.r0, sp.r1, |t, r, v| sp.ff_ptr.add(t * FF + r).write(v));
        } else {
            rust_legacy::down_each(sp.blob, &a[..n], sp.r0, sp.r1, |t, r, v| sp.j.out[t].add(r).write(v));
        }
    }
}

/// Modes 5 and 6: native-format gate/up (5) or down (6) rows.
///
/// # Safety
/// As `Shared::execute` for the claimed span; `sp.b.format` is set for these modes.
unsafe fn native_span(sp: &Span) {
    unsafe {
        let f = sp.b.format.as_ref().unwrap();
        for r in sp.r0..sp.r1 {
            native_row(sp, f, r);
        }
    }
}

/// # Safety
/// As `native_span`, for one row `r` of the span.
unsafe fn native_row(sp: &Span, f: &NativeFormat, r: usize) {
    unsafe {
        let gate = sp.b.mode == 5;
        let (kind, offset, stride, width) =
            if gate { (f.gu, 0, f.gu_row, H) } else { (f.down, f.down_offset, f.down_row, FF) };
        let row = &sp.blob[offset + r * stride..offset + (r + 1) * stride];
        let up = f.up_offset + r * stride..f.up_offset + (r + 1) * stride;
        let mut g = [0.0; 8];
        let mut u = g;
        if kind.original_id() == 42 {
            q2_row(sp, row, &up, &mut g, &mut u);
        } else if gate {
            gate_up_row(sp, kind, GateUpRows { gate: row, up: &sp.blob[up] }, &mut g, &mut u);
        } else {
            down_row(sp, kind, row, &mut g);
        }
        debug_assert_eq!(width, if gate { H } else { FF });
        for t in 0..sp.n {
            if gate {
                sp.ff_ptr.add(t * FF + r).write(rust_simd::silu(g[t], u[t]));
            } else {
                sp.j.out[t].add(r).write(g[t]);
            }
        }
    }
}

/// Q2 rows: `g` gets `row` (gate or down); in gate mode `u` also gets the matching `up` row (byte range `up`).
///
/// # Safety
/// As `native_row`.
unsafe fn q2_row(sp: &Span, row: &[u8], up: &std::ops::Range<usize>, g: &mut [f32; 8], u: &mut [f32; 8]) {
    unsafe {
        let n = sp.n;
        let gate = sp.b.mode == 5;
        let a0 = if gate { &(*sp.j.a[0]).0 } else { &(*sp.a2_ptr).0 };
        let mut a = [a0; 8];
        for t in 0..n {
            a[t] = if gate { &(*sp.j.a[t]).0 } else { &(*sp.a2_ptr.add(t)).0 };
        }
        q2_dot(row, &a[..n], &mut g[..n]);
        if gate {
            q2_dot(&sp.blob[up.clone()], &a[..n], &mut u[..n]);
        }
    }
}

/// The encoded gate row and up row of one hidden unit.
#[derive(Clone, Copy)]
struct GateUpRows<'a> {
    gate: &'a [u8],
    up: &'a [u8],
}

/// Non-Q2 gate/up row pair against the per-token native activations.
///
/// # Safety
/// As `native_row`.
unsafe fn gate_up_row(sp: &Span, kind: Kind, rows: GateUpRows, g: &mut [f32; 8], u: &mut [f32; 8]) {
    unsafe {
        let n = sp.n;
        let mut a = [&*sp.j.na[0]; 8];
        for t in 0..n {
            a[t] = &*sp.j.na[t];
        }
        let route = || rust_native_general::DotRoute { d: rust_simd::dispatch(), gu: true };
        rust_native_general::group_dot(kind, rows.gate, &a[..n], &mut g[..n], route());
        rust_native_general::group_dot(kind, rows.up, &a[..n], &mut u[..n], route());
    }
}

/// Non-Q2 down row against the quantized `hq` activations of the expert.
///
/// # Safety
/// As `native_row`.
unsafe fn down_row(sp: &Span, kind: Kind, row: &[u8], g: &mut [f32; 8]) {
    unsafe {
        let n = sp.n;
        let base = std::ptr::addr_of!((*sp.s).hq).cast::<[u8; 1024]>();
        let mut a: [&[u8]; 8] = [&[]; 8];
        for t in 0..n {
            a[t] = &*base.add(t);
        }
        let route = rust_native_general::DotRoute { d: rust_simd::dispatch(), gu: false };
        let encoded = rust_native_general::EncodedRow { kind, bytes: row, n: FF };
        rust_native_general::group_dot_bytes(encoded, &a[..n], &mut g[..n], route);
    }
}
