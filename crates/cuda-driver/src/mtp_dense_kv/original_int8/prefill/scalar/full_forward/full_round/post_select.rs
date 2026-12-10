//! Builds the post-step selection command: wires the residual rows, token ids, row index and mapped readback
//! addresses of a draft step into the selection kernel launch that records the draft token and probability.

use super::{
    Error, FullCommand, OriginalMtpForwardProgram, Result, SelectionReadback, SelectionSource, SelectionTarget,
    mtp_select,
};

pub(super) fn post_select(p: &OriginalMtpForwardProgram<'_>, j: usize) -> Result<Vec<FullCommand>> {
    let mut v = Vec::new();
    let row_values = p.tail.shape.hc_width();
    let source = SelectionSource {
        residual_rows: p
            .owners
            .scratch
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(p.owners.scratch.bytes, p.addrs.residual_offset, row_values * 4)?
            .qwen_address(),
        row_values,
        token_ids: p.tail.address(34)?,
        row_index: p.tail.address(33)? + 4,
    };
    let target = SelectionTarget { residual: p.addrs.input, token: p.addrs.token };
    let readback = SelectionReadback {
        mapped_token: p.tail.mapped_address(p.tail.max_t * 228 + 256, p.tail.max_t * 4)?,
        step: j,
        probability: p.tail.address(35)?,
        mapped_probability: p.tail.mapped_address(p.tail.max_t * 232 + 320, p.tail.max_t * 4)?,
    };
    mtp_select(&mut v, source, target, readback)?;
    Ok(v)
}
