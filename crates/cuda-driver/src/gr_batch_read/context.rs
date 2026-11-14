//! Methods of `Context`: `gr_microbatch_read`. Functions: `checked_row`, `encode`.
//! Split out of `gr_batch_read` to keep its files under the line limit.

use super::{Context, Error, GrMicrobatchRead, Result};

impl Context<'_> {
    pub fn gr_microbatch_read(&self, tokens: usize, streams: &[f32]) -> Result<GrMicrobatchRead<'_>> {
        GrMicrobatchRead::new(self, tokens, streams)
    }
}
pub(super) fn checked_row(tokens: usize, index: usize, bytes: usize) -> Result<(usize, usize)> {
    if !(1..=64).contains(&tokens) || index >= tokens || bytes == 0 || !bytes.is_multiple_of(4) {
        return Err(Error::InvalidQwenShape);
    }
    Ok((
        tokens.checked_mul(bytes).ok_or(Error::InvalidQwenShape)?,
        index.checked_mul(bytes).ok_or(Error::InvalidQwenShape)?,
    ))
}
pub(super) fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)
        .map_err(|_| Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    Ok(bytes)
}
