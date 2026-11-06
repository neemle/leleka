//! The row work of `Shared::execute`, split by stage: which rows a task owns, which segment of which expert a claimed
//! interval falls in, then the prefault, gate/up or down rows of that segment. Moved out of `impl_shared.rs` by
//! STRA-338 (size); the arithmetic and its order are those of the original.

use super::super::rust_simd::Dispatch;
use super::super::rust_types::{NativeHidden, Q8Zero};
#[allow(unused_imports)]
use super::*;

/// `dot512` or `dot256` of the Q2_0 rows, by the process kernel family.
///
/// # Safety
/// The AVX2 (and, when `dispatch().avx512`, AVX-512) capability that `NativePool::new` admitted;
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

/// True when the IQ gate/up rows of `nr` tokens use the 512-bit multi-token kernel.
fn check_iq_multi512(gu: i32, nr: usize, d: &Dispatch) -> bool {
    (nr as i32) >= d.mt_min && matches!(gu, 16 | 17 | 18 | 21 | 22) && d.iq512
}

/// True when the IQ gate/up rows of `nr` tokens use the 256-bit multi-token kernel.
fn check_iq_multi256(gu: i32, nr: usize, d: &Dispatch) -> bool {
    (nr as i32) >= d.mt_min && (matches!(gu, 16 | 17 | 18 | 21 | 22) || gu == 23 && !d.avx512) && d.iq256
}

/// What one claimed segment (rows `r0..r1` of expert `e`) works on: the three encoded matrices of the expert, its job,
/// its split cell and the batch.
struct Segment<'a> {
    b: &'a Batch,
    j: Job,
    gate: &'a [u8],
    up: &'a [u8],
    down: &'a [u8],
    slot: *mut SplitBuf,
    r0: usize,
    r1: usize,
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
                self.segment(b, e, r0, r1).run();
                at += r1 - r0;
            }
        }
    }
    /// The matrices, job and split cell of expert `e` for rows `r0..r1`.
    ///
    /// # Safety
    /// As `execute`; `e < count`.
    unsafe fn segment<'a>(&self, b: &'a Batch, e: usize, r0: usize, r1: usize) -> Segment<'a> {
        unsafe {
            let j = b.jobs[e];
            let f = b.format;
            let gate = std::slice::from_raw_parts(j.gate, f.up_off);
            let up = std::slice::from_raw_parts(j.up, f.up_off);
            let down = std::slice::from_raw_parts(j.down, f.bytes - f.down_off);
            let slot = self.split[e].get();
            Segment { b, j, gate, up, down, slot, r0, r1 }
        }
    }
}

impl Segment<'_> {
    /// The rows of the segment in the mode of the batch: 7 prefault, 5 gate/up, otherwise down.
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn run(&self) {
        unsafe {
            match self.b.mode {
                7 => self.prefault_rows(),
                5 => self.gate_up_rows(),
                _ => self.down_rows(),
            }
        }
    }
    /// The encoded row `r` of the concatenation gate | up | down (mode 7 walks all three matrices).
    fn prefault_row(&self, r: usize) -> &[u8] {
        let f = self.b.format;
        if r < FF {
            &self.gate[r * f.gu_row..(r + 1) * f.gu_row]
        } else if r < 2 * FF {
            &self.up[(r - FF) * f.gu_row..(r - FF + 1) * f.gu_row]
        } else {
            &self.down[(r - 2 * FF) * f.down_row..(r - 2 * FF + 1) * f.down_row]
        }
    }
    /// Prefault: read the first and the last byte of every encoded row (rows are contiguous, so every page).
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn prefault_rows(&self) {
        unsafe {
            for r in self.r0..self.r1 {
                let row = self.prefault_row(r);
                std::ptr::read_volatile(row.as_ptr());
                std::ptr::read_volatile(row.as_ptr().add(row.len() - 1));
            }
        }
    }
    /// Mode 5: the gate and up rows of every token, `silu(gate, up)` into the hidden rows of the split cell.
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn gate_up_rows(&self) {
        unsafe {
            let f = self.b.format;
            let nr = self.j.rows as usize;
            let mut g = [0.0f32; MAX_ROWS];
            let mut u = [0.0f32; MAX_ROWS];
            for r in self.r0..self.r1 {
                let gr = &self.gate[r * f.gu_row..(r + 1) * f.gu_row];
                let ur = &self.up[r * f.gu_row..(r + 1) * f.gu_row];
                if f.gu == 42 {
                    self.q2_gate_up(gr, ur, &mut g[..nr], &mut u[..nr]);
                } else {
                    self.iq_gate_up(gr, ur, &mut g[..nr], &mut u[..nr]);
                }
                let dst = std::ptr::addr_of_mut!((*self.slot).ff).cast::<f32>();
                for t in 0..nr {
                    dst.add(t * FF + r).write(silu(g[t], u[t]));
                }
            }
        }
    }
    /// Q2_0 gate and up rows against the quantized tokens (`g`, `u` have one value per token).
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn q2_gate_up(&self, gr: &[u8], ur: &[u8], g: &mut [f32], u: &mut [f32]) {
        unsafe {
            let nr = g.len();
            let mut aa = [&*self.j.act[0]; MAX_ROWS];
            for (t, slot) in aa.iter_mut().enumerate().take(nr) {
                *slot = &*self.j.act[t];
            }
            dot_q2(gr, &aa[..nr], g);
            dot_q2(ur, &aa[..nr], u);
        }
    }
    /// IQ and K-quant gate and up rows: the multi-token kernels when the tokens and the CPU admit them, else per token.
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn iq_gate_up(&self, gr: &[u8], ur: &[u8], g: &mut [f32], u: &mut [f32]) {
        unsafe {
            let gu = self.b.format.gu;
            let nr = g.len();
            let mut yy = [(&*self.j.nact[0].cast::<NativeAct>()).q.as_slice(); MAX_ROWS];
            for (t, slot) in yy.iter_mut().enumerate().take(nr) {
                *slot = (&*self.j.nact[t].cast::<NativeAct>()).q.as_slice();
            }
            let d = dispatch();
            if check_iq_multi512(gu, nr, d) {
                super::super::rust_iq::dot_multi512(gu, gr, &yy[..nr], g);
                super::super::rust_iq::dot_multi512(gu, ur, &yy[..nr], u);
            } else if check_iq_multi256(gu, nr, d) {
                super::super::rust_iq::dot_multi256(gu, gr, &yy[..nr], g);
                super::super::rust_iq::dot_multi256(gu, ur, &yy[..nr], u);
            } else {
                for t in 0..nr {
                    g[t] = super::super::rust_iq::dot_single(gu, gr, yy[t]);
                    u[t] = super::super::rust_iq::dot_single(gu, ur, yy[t]);
                }
            }
        }
    }
    /// Mode 6: the down rows of every token, written to the output rows of the job.
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn down_rows(&self) {
        unsafe {
            let f = self.b.format;
            let j = self.j;
            let nr = j.rows as usize;
            let mut g = [0.0f32; MAX_ROWS];
            for r in self.r0..self.r1 {
                let row = &self.down[r * f.down_row..(r + 1) * f.down_row];
                if f.down == 42 {
                    self.q2_down(row, &mut g[..nr]);
                } else {
                    self.iq4nl_down(row, &mut g[..nr]);
                }
                for (t, &v) in g.iter().enumerate().take(nr) {
                    j.output[t].add(r).write(v);
                }
            }
        }
    }
    /// A Q2_0 down row against the requantized hidden rows (`g` has one value per token).
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn q2_down(&self, row: &[u8], g: &mut [f32]) {
        unsafe {
            let nr = g.len();
            let base = std::ptr::addr_of!((*self.slot).a2).cast::<ActQ>();
            let mut aa = [&*base; MAX_ROWS];
            for (t, slot) in aa.iter_mut().enumerate().take(nr) {
                *slot = &*base.add(t);
            }
            dot_q2(row, &aa[..nr], g);
        }
    }
    /// An IQ4_NL down row against the requantized hidden rows.
    ///
    /// # Safety
    /// As `Shared::execute`.
    unsafe fn iq4nl_down(&self, row: &[u8], g: &mut [f32]) {
        unsafe {
            let nr = g.len();
            let base = std::ptr::addr_of!((*self.slot).hq).cast::<NativeHidden>();
            let empty: &[Q8Zero] = &[];
            let mut yy = [empty; MAX_ROWS];
            for (t, slot) in yy.iter_mut().enumerate().take(nr) {
                *slot = &(*base.add(t)).q;
            }
            let d = dispatch();
            let single = (nr as i32) < d.mt_min || !d.iq4nl;
            super::super::rust_iq::iq4nl(row, &yy[..nr], g, single);
        }
    }
}
