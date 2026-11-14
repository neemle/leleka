//! Size constants of the QSA prompt index workspace derived from the serving context (score row stride, the eleven
//! buffer sizes), the f32 little-endian encoder for uploads and the Context constructors.

use super::{Context, Error, QsaPromptIndexWorkspace, Result};

/// Score row stride (blocks plus tail and spare) of the configured serving context: `65538` at 262144 cells.
pub(super) fn max_blocks() -> usize {
    crate::serving_context::geometry().max_blocks()
}
// pooled,tail,dead,block_position,raw,K,V,Qfull,IndexQ,scores,status.
pub(super) fn sizes() -> [usize; 11] {
    let g = crate::serving_context::geometry();
    [
        g.pooled_rows() * 128 * 4,
        384 * 4,
        128 * 4,
        4,
        64 * 128 * 4,
        4,
        4,
        64 * 12288 * 4,
        64 * 512 * 4,
        64 * g.max_blocks() * 4,
        64,
    ]
}
impl Context<'_> {
    pub fn qsa_prompt_index_workspace(&self) -> Result<QsaPromptIndexWorkspace<'_>> {
        QsaPromptIndexWorkspace::new(self)
    }
    pub fn qsa_prompt_index_workspace_for_capacity(&self, capacity: usize) -> Result<QsaPromptIndexWorkspace<'_>> {
        QsaPromptIndexWorkspace::new_capacity(self, capacity)
    }
}
pub(super) fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len() * 4).map_err(|_| Error::HostAllocation)?;
    v.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    Ok(v)
}
