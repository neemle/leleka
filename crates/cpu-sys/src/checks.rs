//! Operand length and shape checks shared by the scalar and SIMD kernels.

use super::{
    ActRef, AttnShape, BLOCK_ELEMS, KernelError, MAX_DOT_LEN, MULTI_MAX, MXFP4_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8rRef,
    TILE_MAX,
};

pub(super) fn check_i8(w: &[i8], x: &[i8]) -> Result<(), KernelError> {
    if w.len() != x.len() {
        return Err(KernelError::LengthMismatch);
    }
    if x.len() > MAX_DOT_LEN {
        return Err(KernelError::TooLong);
    }
    Ok(())
}

pub(super) fn check_i4(w4: &[u8], x: &[i8]) -> Result<(), KernelError> {
    if w4.len() != x.len().div_ceil(2) {
        return Err(KernelError::LengthMismatch);
    }
    if x.len() > MAX_DOT_LEN {
        return Err(KernelError::TooLong);
    }
    Ok(())
}

pub(super) fn check_mx(x: &[u8], y: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(MXFP4_BLOCK_BYTES) || !y.len().is_multiple_of(Q8_0_BLOCK_BYTES) {
        return Err(KernelError::LengthMismatch);
    }
    let blocks = x.len() / MXFP4_BLOCK_BYTES;
    if blocks != y.len() / Q8_0_BLOCK_BYTES {
        return Err(KernelError::LengthMismatch);
    }
    Ok(blocks)
}

pub(super) fn check_mx_out(blocks: usize, out: &[i32]) -> Result<(), KernelError> {
    if out.len() == blocks {
        Ok(())
    } else {
        Err(KernelError::LengthMismatch)
    }
}

pub(super) fn check_q8r(x: &[u8], ys: &[f32], yq: &[i8]) -> Result<usize, KernelError> {
    let blocks = ys.len();
    if yq.len() != blocks * BLOCK_ELEMS || x.len() != blocks * MXFP4_BLOCK_BYTES {
        return Err(KernelError::LengthMismatch);
    }
    Ok(blocks)
}

pub(super) fn check_q8(x: &[u8], y: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(Q8_0_BLOCK_BYTES) || x.len() != y.len() {
        return Err(KernelError::LengthMismatch);
    }
    Ok(x.len() / Q8_0_BLOCK_BYTES)
}

/// Checks a multi-activation call: one row of `block_bytes`-byte blocks, 1 to [`MULTI_MAX`] activations of
/// as many blocks, and one output per activation.
pub(super) fn check_multi(x: &[u8], acts: &[Q8rRef], out: &[f32], block_bytes: usize) -> Result<(), KernelError> {
    if acts.is_empty() || acts.len() > MULTI_MAX {
        return Err(KernelError::ActivationCount);
    }
    let blocks = x.len() / block_bytes;
    let ok = x.len() == blocks * block_bytes
        && acts
            .iter()
            .all(|a| a.scales.len() == blocks && a.quants.len() == blocks * BLOCK_ELEMS)
        && out.len() == acts.len();
    if ok { Ok(()) } else { Err(KernelError::LengthMismatch) }
}

pub(super) fn check_quantize(x: &[f32], out: &[u8]) -> Result<usize, KernelError> {
    if !x.len().is_multiple_of(BLOCK_ELEMS) || out.len() != x.len() / BLOCK_ELEMS * Q8_0_BLOCK_BYTES {
        return Err(KernelError::LengthMismatch);
    }
    Ok(x.len() / BLOCK_ELEMS)
}

// -------------------------------------------------------------------------- attention -----------

/// Largest start offset plus width a strided read may touch, or `None` when it would overflow.
pub(super) fn strided_extent(count: usize, stride: usize, width: usize) -> Option<usize> {
    if count == 0 {
        return Some(0);
    }
    (count - 1).checked_mul(stride)?.checked_add(width)
}

pub(super) fn check_strided(count: usize, stride: usize, width: usize, data_len: usize) -> Result<(), KernelError> {
    if width == 0 || strided_extent(count, stride, width).is_none_or(|need| need > data_len) {
        return Err(KernelError::LengthMismatch);
    }
    Ok(())
}

/// Checks the shapes of a group of `heads` query heads (`q.len() = heads * hd`) over `n` positions.
pub(super) fn check_scores(
    q: &[f32],
    keys_len: usize,
    shape: AttnShape,
    out: &[f32],
) -> Result<(), KernelError> {
    let AttnShape { heads, n, stride } = shape;
    if heads == 0 || q.is_empty() || !q.len().is_multiple_of(heads) {
        return Err(KernelError::LengthMismatch);
    }
    check_strided(n, stride, q.len() / heads, keys_len)?;
    if heads.checked_mul(n).is_none_or(|need| out.len() < need) {
        return Err(KernelError::LengthMismatch);
    }
    Ok(())
}

pub(super) fn check_weighted_sum(
    weights: &[f32],
    values_len: usize,
    shape: AttnShape,
    out: &[f32],
) -> Result<(), KernelError> {
    let AttnShape { heads, n, stride } = shape;
    if heads == 0 || out.is_empty() || !out.len().is_multiple_of(heads) {
        return Err(KernelError::LengthMismatch);
    }
    check_strided(n, stride, out.len() / heads, values_len)?;
    if heads.checked_mul(n).is_none_or(|need| weights.len() < need) {
        return Err(KernelError::LengthMismatch);
    }
    Ok(())
}

pub(super) fn check_swiglu(gate: &[f32], up: &[f32], out: &[f32]) -> Result<(), KernelError> {
    if gate.len() == up.len() && gate.len() == out.len() {
        Ok(())
    } else {
        Err(KernelError::LengthMismatch)
    }
}

/// Checks a tile: `x.len()` rows of `block_bytes`-byte blocks against activations, and an output of
/// `rows * activations` values.
pub(super) fn check_tile(x: &[&[u8]], acts: &[ActRef], out: &[f32], block_bytes: usize) -> Result<(), KernelError> {
    let (rows, n_acts) = (x.len(), acts.len());
    if rows == 0 || rows > TILE_MAX || n_acts == 0 || n_acts > TILE_MAX {
        return Err(KernelError::TileShape);
    }
    let blocks = x[0].len() / block_bytes;
    let ok = x.iter().all(|r| r.len() == blocks * block_bytes)
        && acts.iter().all(|a| activation_fits(a, blocks))
        && out.len() == rows * n_acts;
    if ok { Ok(()) } else { Err(KernelError::LengthMismatch) }
}

/// Whether an activation holds `blocks` blocks of scales, broadcast scales, quants and corrections.
fn activation_fits(a: &ActRef, blocks: usize) -> bool {
    a.scales.len() == blocks
        && a.scales_bcast.len() == blocks * 8
        && a.quants.len() == blocks * BLOCK_ELEMS
        && a.corr.len() == blocks * 8
}
