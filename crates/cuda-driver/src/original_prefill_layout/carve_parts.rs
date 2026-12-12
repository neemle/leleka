//! Carve helpers of the prefill layout, split out by STRA-338 size pass 2.

use super::{Alloc, Dims, Error, Result, add, mul};

pub(super) fn take_kv_q4(a: &mut Alloc, rows: usize, head_dim: usize) -> Result<()> {
    if head_dim == 0 || !head_dim.is_multiple_of(32) {
        return Err(Error::InvalidSize);
    }
    let per_head = mul(head_dim / 32, 18)?;
    a.rows("kv_k_q4", rows, per_head, 1)?;
    a.rows("kv_v_q4", rows, per_head, 1)?;
    Ok(())
}

pub(super) fn take_kv_int8(a: &mut Alloc, rows: usize, head_dim: usize, without_key: bool) -> Result<()> {
    if head_dim == 0 || !head_dim.is_multiple_of(64) {
        return Err(Error::InvalidSize);
    }
    if !without_key {
        a.rows("kv_k_q", rows, head_dim, 1)?;
    }
    a.rows("kv_v_q", rows, head_dim, 1)?;
    if !without_key {
        a.rows("kv_k_scale", rows, head_dim / 64, 2)?;
    }
    a.rows("kv_v_scale", rows, head_dim / 64, 2)?;
    Ok(())
}

pub(super) fn take_ple(a: &mut Alloc, model: Dims, t: usize) -> Result<()> {
    a.rows("ple_emb", t, model.n, 4)?;
    a.take("ple_norm", model.hc_width(), 4)?;
    Ok(())
}

/// Moves the spans of one shared-region half behind the region's offset into the parent carve.
pub(super) fn merge_spans(a: &mut Alloc, layout: &mut Alloc, region_offset: usize) -> Result<()> {
    for span in &mut layout.spans {
        span.offset = add(span.offset, region_offset)?;
    }
    a.spans.try_reserve(layout.spans.len()).map_err(|_| Error::HostAllocation)?;
    a.spans.append(&mut layout.spans);
    Ok(())
}
