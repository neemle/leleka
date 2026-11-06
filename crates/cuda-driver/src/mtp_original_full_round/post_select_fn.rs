//! Moved out of the parent module by STRA-338: fn post_select.

#[allow(unused_imports)]
use super::*;

pub(super) fn post_select(p: &OriginalMtpForwardProgram<'_>, j: usize) -> Result<Vec<FullCommand>> {
    let mut v = Vec::new();
    mtp_select(
        &mut v,
        p.owners
            .scratch
            .handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(p.owners.scratch.bytes, p.addrs.residual_offset, 40960)?
            .qwen_address(),
        p.tail.address(34)?,
        p.tail.address(33)? + 4,
        p.addrs.input,
        p.addrs.token,
        p.tail.mapped_address(p.tail.max_t * 228 + 256, p.tail.max_t * 4)?,
        j,
        p.tail.address(35)?,
        p.tail.mapped_address(p.tail.max_t * 232 + 320, p.tail.max_t * 4)?,
    )?;
    Ok(v)
}
