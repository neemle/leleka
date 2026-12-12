//! Launch geometry admission of the sealed scalar kernels: the block shapes they are built for, and the dynamic shared
//! sizes of the hyper-connection down kernel, which scale with the model's hidden width.
use crate::{Error, Result};

/// Launch geometry as the caller supplied it; `validate` admits only the fixed shapes of the sealed kernels.
#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub(super) grid: [u32; 3],
    pub(super) block: [u32; 3],
    pub(super) shared: u32,
    pub(super) stream: usize,
}

impl Geometry {
    /// `gr_width` is the hidden width the down kernel was configured for (zero before that: no dynamic shared memory).
    pub(super) fn validate(&self, gr_width: usize) -> Result<()> {
        if self.grid.contains(&0) || !block_ok(self.block) || !shared_ok(self.shared, gr_width) || self.stream == 0 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
}

fn block_ok(block: [u32; 3]) -> bool {
    matches!(block, [64, 1, 1] | [128, 1, 1] | [256, 1, 1] | [1024, 1, 1] | [32, 4, 1] | [32, 8, 1] | [32, 1, 1])
}

/// The down kernel stages one tile per token of up to eight tokens: a whole hidden row of f32 (staged and plain
/// variants) or half of it (the sm75 plain variant).
fn shared_ok(shared: u32, gr_width: usize) -> bool {
    shared == 0 || (1..=8).any(|t| shared as usize == t * gr_width * 4 || shared as usize == t * gr_width * 2)
}

#[cfg(test)]
mod tests;
