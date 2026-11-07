//! The row work of `Shared::execute`, split by stage: which interval a task owns, which scratch cells a claimed segment
//! uses, then the legacy planar kernels (modes 1-4) or the native-format kernels (modes 5 and 6) over its rows.
//! Moved out of `impl_shared.rs` by STRA-338 (size); the arithmetic and its order are those of the original.

use super::super::rust_simd::{dispatch, silu};
use super::super::rust_types::ActQ;
#[allow(unused_imports)]
use super::*;

/// Rows per expert in one phase: the gate/up rows (`FF`) in modes 1, 3 and 5, the down rows (`H`) otherwise.
fn rows_per_expert(mode: u32) -> usize {
    if mode == 1 || mode == 3 || mode == 5 { FF } else { H }
}

/// The half-open interval of the batch global row index that task `i` owns.
fn task_interval(b: &Batch, i: usize, per: usize) -> (usize, usize) {
    if b.mode <= 2 {
        let e = i / b.parts;
        let p = i % b.parts;
        (e * per + per * p / b.parts, e * per + per * (p + 1) / b.parts)
    } else {
        (b.rows * i / b.tasks, b.rows * (i + 1) / b.tasks)
    }
}

/// `dot512` or `dot256` of the Q2_0 rows, by the process kernel family.
///
/// # Safety
/// The AVX2 (and, when `dispatch().avx512`, AVX-512) capability that `ExpertPool::new` admitted;
/// `a.len() == out.len()`.
unsafe fn dot_q2(row: &[u8], a: &[&ActQ], out: &mut [f32]) {
    unsafe {
        if dispatch().avx512 {
            super::super::rust_q2::dot512(row, a, out);
        } else {
            super::super::rust_q2::dot256(row, a, out);
        }
    }
}

/// What one claimed segment (rows `r0..r1` of expert `e`) works on: the job and encoded blob of the expert, its scratch
/// cells and the batch.
struct Segment<'a> {
    b: &'a Batch,
    j: Job,
    blob: &'a [u8],
    ff: *mut f32,
    a2: *const PlanarActivation,
    hq: *const [u8; 1024],
    r0: usize,
    r1: usize,
}

impl Shared {
    /// # Safety
    /// The caller holds a successful epoch-tagged claim of task `i` (or is the host running the single-worker path with
    /// all workers parked) and `id` is its exclusive scratch index. `batch.jobs[..]` pointers are live until the
    /// done+parked barriers. Modes 1/2 are only reached with `nt == 1` jobs; modes 0/3..6 bound `nt <= 8` and rows by
    /// FF/H.
    pub(super) unsafe fn execute(&self, i: usize, id: usize) {
        // SAFETY: the claim of task `i` makes `batch` published and immutable until the done+parked barriers.
        unsafe {
            let b = &*self.batch.get();
            if b.mode == 0 {
                self.execute_whole(b, i, id);
                return;
            }
            let per = rows_per_expert(b.mode);
            let (mut at, end) = task_interval(b, i, per);
            while at < end {
                let e = at / per;
                let r0 = at % per;
                let r1 = per.min(r0 + end - at);
                self.execute_segment(b, e, r0, r1);
                at += r1 - r0;
            }
        }
    }
    /// Mode 0: task `i` is one whole expert, computed with the host or worker scratch `id`.
    ///
    /// # Safety
    /// As `execute`.
    unsafe fn execute_whole(&self, b: &Batch, i: usize, id: usize) {
        unsafe {
            let j = b.jobs[i];
            let a = &*j.a[0];
            let out = std::slice::from_raw_parts_mut(j.out[0], H);
            super::super::rust_legacy::whole_single(
                std::slice::from_raw_parts(j.blob, j.len),
                a,
                out,
                &mut *self.scratch[id].get(),
            );
        }
    }
    /// Rows `r0..r1` of expert `e` in a mode other than 0.
    ///
    /// # Safety
    /// As `execute`; `e` is below the job count of the batch and the split/single cells of `e` exist.
    unsafe fn execute_segment(&self, b: &Batch, e: usize, r0: usize, r1: usize) {
        unsafe {
            let seg = self.segment(b, e, r0, r1);
            if b.mode <= 4 {
                seg.planar_rows();
            } else {
                seg.native_rows();
            }
        }
    }
    /// The job of expert `e` and its scratch cells: the single-split cells in modes 1/2, the split cells otherwise.
    ///
    /// # Safety
    /// As `execute_segment`.
    unsafe fn segment<'a>(&self, b: &'a Batch, e: usize, r0: usize, r1: usize) -> Segment<'a> {
        unsafe {
            let j = b.jobs[e];
            let s = self.split[e].get();
            let (ff, a2) = if b.mode <= 2 {
                let z = self.single[e].get();
                (std::ptr::addr_of_mut!((*z).ff).cast::<f32>(), std::ptr::addr_of!((*z).a2))
            } else {
                (std::ptr::addr_of_mut!((*s).ff).cast::<f32>(), std::ptr::addr_of!((*s).a2).cast::<PlanarActivation>())
            };
            let blob = std::slice::from_raw_parts(j.blob, j.len);
            let hq = std::ptr::addr_of!((*s).hq).cast::<[u8; 1024]>();
            Segment { b, j, blob, ff, a2, hq, r0, r1 }
        }
    }
}

impl Segment<'_> {
    /// Modes 1-4: the legacy planar Q2 kernels. Gate rows (modes 1, 3) read the activations of the jobs and write `ff`;
    /// down rows (modes 2, 4) read the quantized hidden rows of `a2` and write the outputs of the jobs.
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn planar_rows(&self) {
        unsafe {
            let j = self.j;
            let ff_ptr = self.ff;
            let n = j.nt;
            let gate = self.b.mode == 1 || self.b.mode == 3;
            let a0 = if gate { j.a[0] } else { self.a2 };
            let mut a = [&*a0; 8];
            for (t, slot) in a.iter_mut().enumerate().take(n) {
                *slot = if gate { &*j.a[t] } else { &*self.a2.add(t) };
            }
            if gate {
                super::super::rust_legacy::gate_each(self.blob, &a[..n], self.r0, self.r1, |t, r, v| {
                    ff_ptr.add(t * FF + r).write(v)
                });
            } else {
                super::super::rust_legacy::down_each(self.blob, &a[..n], self.r0, self.r1, |t, r, v| {
                    j.out[t].add(r).write(v)
                });
            }
        }
    }
    /// Modes 5 and 6: the native-format kernels, one row at a time for all `nt` tokens.
    ///
    /// # Safety
    /// As `Shared::execute`; the batch holds a format.
    unsafe fn native_rows(&self) {
        unsafe {
            let f = self.b.format.as_ref().unwrap();
            let mut g = [0.0; 8];
            let mut u = g;
            for r in self.r0..self.r1 {
                self.native_row(f, r, &mut g, &mut u);
                self.write_row(r, &g, &u);
            }
        }
    }
    /// The dot products of row `r` for every token: `g` (and `u` in mode 5, the up row).
    ///
    /// # Safety
    /// As `native_rows`.
    unsafe fn native_row(&self, f: &NativeFormat, r: usize, g: &mut [f32; 8], u: &mut [f32; 8]) {
        unsafe {
            let gate_up = self.b.mode == 5;
            let (kind, offset, stride, width) =
                if gate_up { (f.gu, 0, f.gu_row, H) } else { (f.down, f.down_offset, f.down_row, FF) };
            let row = &self.blob[offset + r * stride..offset + (r + 1) * stride];
            if kind.original_id() == 42 {
                self.q2_row(f, r, row, g, u);
            } else if gate_up {
                self.native_gate_up_row(f, r, row, g, u);
            } else {
                self.native_down_row(f, row, g);
            }
            debug_assert_eq!(width, if gate_up { H } else { FF });
        }
    }
    /// The up row `r` of the encoded blob (mode 5).
    fn up_row(&self, f: &NativeFormat, r: usize) -> &[u8] {
        let stride = f.gu_row;
        &self.blob[f.up_offset + r * stride..f.up_offset + (r + 1) * stride]
    }
    /// Q2_0 rows (planar activations): the gate row, then in mode 5 the up row.
    ///
    /// # Safety
    /// As `native_rows`.
    unsafe fn q2_row(&self, f: &NativeFormat, r: usize, row: &[u8], g: &mut [f32; 8], u: &mut [f32; 8]) {
        unsafe {
            let j = self.j;
            let n = j.nt;
            let gate_up = self.b.mode == 5;
            let a0 = if gate_up { &(*j.a[0]).0 } else { &(*self.a2).0 };
            let mut a = [a0; 8];
            for (t, slot) in a.iter_mut().enumerate().take(n) {
                *slot = if gate_up { &(*j.a[t]).0 } else { &(*self.a2.add(t)).0 };
            }
            dot_q2(row, &a[..n], &mut g[..n]);
            if gate_up {
                dot_q2(self.up_row(f, r), &a[..n], &mut u[..n]);
            }
        }
    }
    /// Other gate/up formats: the gate row, then the up row, over the native activations.
    ///
    /// # Safety
    /// As `native_rows`.
    unsafe fn native_gate_up_row(&self, f: &NativeFormat, r: usize, row: &[u8], g: &mut [f32; 8], u: &mut [f32; 8]) {
        unsafe {
            let j = self.j;
            let n = j.nt;
            let mut a = [&*j.na[0]; 8];
            for (t, slot) in a.iter_mut().enumerate().take(n) {
                *slot = &*j.na[t];
            }
            let d = dispatch();
            super::super::rust_native_general::group_dot(f.gu, row, &a[..n], &mut g[..n], d, true);
            super::super::rust_native_general::group_dot(f.gu, self.up_row(f, r), &a[..n], &mut u[..n], d, true);
        }
    }
    /// Other down formats: the down row over the hidden rows of the split cell (`hq`).
    ///
    /// # Safety
    /// As `native_rows`.
    unsafe fn native_down_row(&self, f: &NativeFormat, row: &[u8], g: &mut [f32; 8]) {
        unsafe {
            let n = self.j.nt;
            let mut a: [&[u8]; 8] = [&[]; 8];
            for (t, slot) in a.iter_mut().enumerate().take(n) {
                *slot = &*self.hq.add(t);
            }
            super::super::rust_native_general::group_dot_bytes(
                f.down,
                row,
                FF,
                &a[..n],
                &mut g[..n],
                dispatch(),
                false,
            );
        }
    }
    /// Row `r` of every token: `silu(g, u)` into the hidden rows (mode 5) or `g` into the output of the job (mode 6).
    ///
    /// # Safety
    /// As `native_rows`.
    unsafe fn write_row(&self, r: usize, g: &[f32; 8], u: &[f32; 8]) {
        unsafe {
            let j = self.j;
            for t in 0..j.nt {
                if self.b.mode == 5 {
                    self.ff.add(t * FF + r).write(silu(g[t], u[t]));
                } else {
                    j.out[t].add(r).write(g[t]);
                }
            }
        }
    }
}
