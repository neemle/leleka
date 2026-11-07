//! The stages of `NativePool::compute_borrowed` that are not the dispatch itself: the admission of a borrowed group
//! (shape, extents, pair bounds, disjoint destination rows), the quantization of its tokens, the job table, and the
//! check of its output. Moved out of `impl_nativepool_2.rs` by STRA-338 (size); the checks run in the original order.

use super::super::{BorrowedExpert, BorrowedGroup, MAX_OUT_ROWS};
use super::impl_nativepool::{check_extents, quantize_q2_act};
#[allow(unused_imports)]
use super::*;

/// True when the group and the output have admissible dimensions: 1..=MAX_JOBS experts, 1..=MAX_ROWS whole tokens,
/// a stride, whole output rows.
fn check_group_dims(group: &BorrowedGroup<'_>, out_len: usize) -> bool {
    (1..=MAX_JOBS).contains(&group.experts.len())
        && group.tokens.len().is_multiple_of(H)
        && (1..=MAX_ROWS).contains(&(group.tokens.len() / H))
        && group.stride != 0
        && out_len.is_multiple_of(H)
}

/// The destination rows claimed so far by the pairs of a group, and the tokens some pair uses.
struct Claims {
    written: [u64; MAX_OUT_ROWS / 64],
    used: [bool; MAX_ROWS],
    ntok: usize,
    stride: usize,
    out_rows: usize,
}

impl Claims {
    fn new(ntok: usize, stride: usize, out_rows: usize) -> Self {
        Self { written: [0u64; MAX_OUT_ROWS / 64], used: [false; MAX_ROWS], ntok, stride, out_rows }
    }
    /// Claims output row `token * stride + slot`: in bounds and not claimed before, else `Shape`.
    fn claim(&mut self, token: usize, slot: usize) -> Result<()> {
        if token >= self.ntok || slot >= self.stride {
            return Err(Error::Shape);
        }
        let row = token.checked_mul(self.stride).and_then(|r| r.checked_add(slot)).ok_or(Error::Shape)?;
        if row >= self.out_rows || self.written[row / 64] >> (row % 64) & 1 != 0 {
            return Err(Error::Shape);
        }
        self.written[row / 64] |= 1 << (row % 64);
        self.used[token] = true;
        Ok(())
    }
}

/// One expert of a group: its extents, its 1..=MAX_ROWS pairs, and the claim of every pair destination row.
fn validate_expert(f: &NativeFmt, x: &BorrowedExpert<'_>, claims: &mut Claims) -> Result<()> {
    if !check_extents(x, f) || !(1..=MAX_ROWS).contains(&x.pairs.len()) {
        return Err(Error::Shape);
    }
    for &(token, slot) in x.pairs {
        claims.claim(token, slot)?;
    }
    Ok(())
}

/// Validates the ENTIRE group (dimensions, extents, pair bounds, disjoint destinations); returns the tokens in use.
pub(super) fn admit_group(f: &NativeFmt, group: &BorrowedGroup<'_>, out_len: usize) -> Result<[bool; MAX_ROWS]> {
    if !check_group_dims(group, out_len) {
        return Err(Error::Shape);
    }
    let ntok = group.tokens.len() / H;
    let out_rows = out_len / H;
    if out_rows > MAX_OUT_ROWS {
        return Err(Error::Shape);
    }
    let mut claims = Claims::new(ntok, group.stride, out_rows);
    for x in group.experts {
        validate_expert(f, x, &mut claims)?;
    }
    Ok(claims.used)
}

/// `NonFinite` when any destination row of any pair of `out` holds a non-finite value.
pub(super) fn validate_group_output(group: &BorrowedGroup<'_>, out: &[f32]) -> Result<()> {
    for x in group.experts {
        for &(token, slot) in x.pairs {
            let at = (token * group.stride + slot) * H;
            if !all_finite(&out[at..at + H]) {
                return Err(Error::NonFinite);
            }
        }
    }
    Ok(())
}

/// Quantizes every used token of the group once: Q8 (one) for Q2_0 gate/up matrices, Q8_K otherwise.
///
/// # Safety
/// AVX2 (and AVX-512 when `dispatch().avx512`) admitted by `NativePool::new`; `tokens.len() <= MAX_ROWS * H`.
pub(super) unsafe fn quantize_tokens(
    f: &NativeFmt,
    tokens: &[f32],
    used: &[bool; MAX_ROWS],
    ta: &mut [ActQ; MAX_ROWS],
    tn: &mut [NativeAct; MAX_ROWS],
) {
    unsafe {
        for t in (0..tokens.len() / H).filter(|&t| used[t]) {
            let x = &tokens[t * H..(t + 1) * H];
            if f.gu == 42 {
                quantize_q2_act(x, &mut ta[t]);
            } else if super::super::rust_quant::q8k_fast() {
                super::super::rust_quant::q8_k_avx2(x, &mut tn[t].q);
            } else {
                super::super::rust_quant::q8_k(x, &mut tn[t].q);
            }
        }
    }
}

/// The job of one expert of a group: its matrices in place, and per pair the activation of the token and the
/// output row.
///
/// # Safety
/// `base` points at the output of the group, which has a row `token * stride + slot` for every pair.
pub(super) unsafe fn describe_expert(
    x: &BorrowedExpert<'_>,
    ta: &[ActQ; MAX_ROWS],
    tn: &[NativeAct; MAX_ROWS],
    base: *mut f32,
    stride: usize,
) -> Job {
    unsafe {
        let mut job = Job {
            gate: x.gate.as_ptr(),
            up: x.up.as_ptr(),
            down: x.down.as_ptr(),
            rows: x.pairs.len() as i32,
            ..Job::default()
        };
        for (t, &(token, slot)) in x.pairs.iter().enumerate() {
            job.act[t] = ta.as_ptr().add(token);
            job.nact[t] = tn.as_ptr().add(token).cast();
            job.output[t] = base.add((token * stride + slot) * H);
        }
        job
    }
}
