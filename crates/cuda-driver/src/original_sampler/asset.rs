//! Loads the sealed PTX asset of the Original sampler, builds a kernel Launch description, and opens the sampler
//! from a Context.

use super::{ASSET_PIN, Arg, Command, Context, Launch, OriginalSampler, Result};

pub(super) fn asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("../original_sampler.ptx"), "\0").as_bytes(), ASSET_PIN)
}
impl Launch {
    pub(super) fn new(entry: usize, grid: [u32; 2], block: u32, shared: u32, args: Vec<Arg>) -> Self {
        Self { entry, grid, block, shared, args: Command::new(args) }
    }
}
impl Context<'_> {
    pub fn original_sampler(&self, rows: usize, vocab: usize, history: usize) -> Result<OriginalSampler<'_>> {
        OriginalSampler::new(self, rows, vocab, history)
    }
}
