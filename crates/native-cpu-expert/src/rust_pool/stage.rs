//! STRA-338 size4: host-side staging of a published batch (job table, activation quantization), shared by the
//! owned (`compute_batch`) and borrowed (`compute_borrowed`) paths. Every function runs only while all workers are
//! parked, so the host is the sole accessor of `batch` and the activation cells.

use super::super::rust_quant;
use super::{ActQ, Batch, H, Job, MAX_ROWS, NativeFmt, PreparedJob, Shared, dispatch};

/// Quantize one hidden row to the Q8 one-block activation (AVX-512 or AVX2 path).
///
/// # Safety
/// `x` is one `H`-float row; the quantizers need the AVX2/AVX-512 features `dispatch()` reported.
unsafe fn q8_one(x: &[f32], dst: &mut ActQ) {
    unsafe {
        if dispatch().avx512 {
            rust_quant::q8_one_avx512(x, dst);
        } else {
            rust_quant::q8_one_avx2(x, dst);
        }
    }
}

impl Shared {
    /// Fill `b.jobs[e]` from owned job `j` and quantize its input rows into the per-job activation cells.
    ///
    /// # Safety
    /// All workers parked (exclusive access to `b` and to the cells of job `e`); `e < MAX_JOBS`, `j.rows <= MAX_ROWS`.
    pub(super) unsafe fn describe_owned(&self, b: &mut Batch, e: usize, j: &mut PreparedJob, f: NativeFmt) {
        unsafe {
            let p = j.blob.as_ptr();
            b.jobs[e] =
                Job { gate: p, up: p.add(f.up_off), down: p.add(f.down_off), rows: j.rows as i32, ..Job::default() };
            for t in 0..j.rows {
                let x = &j.input[t * H..(t + 1) * H];
                b.jobs[e].output[t] = j.output.as_mut_ptr().add(t * H);
                b.jobs[e].act[t] = (*self.act[e].get()).as_ptr().add(t);
                b.jobs[e].nact[t] = (*self.nact[e].get()).as_ptr().add(t).cast();
                let ptr = (*self.act[e].get()).as_mut_ptr().add(t);
                if f.gu == 42 {
                    q8_one(x, &mut *ptr);
                } else {
                    let ptr = (*self.nact[e].get()).as_mut_ptr().add(t);
                    rust_quant::q8_k(x, &mut (*ptr).q);
                }
            }
        }
    }

    /// Requantize the gate/up outputs of the first `count` jobs (phase 5) into the down-phase activations.
    ///
    /// # Safety
    /// All workers parked after phase 5; job rows were admitted before publication.
    pub(super) unsafe fn requantize_split(&self, f: NativeFmt, count: usize) {
        unsafe {
            let b = &*self.batch.get();
            for e in 0..count {
                let rows = b.jobs[e].rows as usize;
                let s = &mut *self.split[e].get();
                for t in 0..rows {
                    if f.down == 42 {
                        q8_one(&s.ff[t], &mut s.a2[t]);
                    } else {
                        rust_quant::q8_zero(&s.ff[t], &mut s.hq[t].q);
                    }
                }
            }
        }
    }

    /// Quantize every token a borrowed group uses once (`used[t]`) into the shared token activation cells.
    ///
    /// # Safety
    /// All workers parked; `tokens.len() == ntok * H`, `ntok <= MAX_ROWS`.
    pub(super) unsafe fn quantize_tokens(&self, f: NativeFmt, tokens: &[f32], used: &[bool; MAX_ROWS]) {
        unsafe {
            let ta = &mut *self.tok_act[0].get();
            let tn = &mut *self.tok_nact[0].get();
            for t in (0..tokens.len() / H).filter(|&t| used[t]) {
                let x = &tokens[t * H..(t + 1) * H];
                if f.gu == 42 {
                    q8_one(x, &mut ta[t]);
                } else if rust_quant::q8k_fast() {
                    rust_quant::q8_k_avx2(x, &mut tn[t].q);
                } else {
                    rust_quant::q8_k(x, &mut tn[t].q);
                }
            }
        }
    }

    /// Fill the job table from the experts of a borrowed group; outputs point straight into `base` (the caller's rows).
    ///
    /// # Safety
    /// All workers parked; the group's matrices and `base` outlive the phases; destinations are pairwise disjoint rows.
    pub(super) unsafe fn describe_borrowed(
        &self,
        f: NativeFmt,
        experts: &[super::super::BorrowedExpert<'_>],
        stride: usize,
        base: *mut f32,
    ) {
        unsafe {
            let ta = &*self.tok_act[0].get();
            let tn = &*self.tok_nact[0].get();
            let b = &mut *self.batch.get();
            b.format = f;
            b.count = experts.len();
            for (e, x) in experts.iter().enumerate() {
                b.jobs[e] = Job {
                    gate: x.gate.as_ptr(),
                    up: x.up.as_ptr(),
                    down: x.down.as_ptr(),
                    rows: x.pairs.len() as i32,
                    ..Job::default()
                };
                for (t, &(token, slot)) in x.pairs.iter().enumerate() {
                    b.jobs[e].act[t] = ta.as_ptr().add(token);
                    b.jobs[e].nact[t] = tn.as_ptr().add(token).cast();
                    b.jobs[e].output[t] = base.add((token * stride + slot) * H);
                }
            }
        }
    }
}
