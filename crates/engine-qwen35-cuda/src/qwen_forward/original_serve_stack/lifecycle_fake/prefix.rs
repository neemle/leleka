//! The prefix cache's device seam: `PrefixDevice` over the scripted device. The recurrent state is a digest of every
//! token read in order and the positional buffer is a token per cell, so a restore that mixes up cells or states shows
//! as soon as it is used.
use super::{FakeDevice, GRID};
use crate::prefix_cache::ByteSize;
use crate::qwen_forward::contract::Error;

use super::super::PrefixDevice;

/// The state a checkpoint parks: where the session stood and the digest of the tokens it had read.
pub(crate) struct FakeState {
    position: u64,
    digest: u64,
}

impl ByteSize for FakeState {
    fn byte_size(&self) -> usize {
        100
    }
}

/// The cells of one block.
pub(crate) struct FakeBlock {
    cells: Vec<i32>,
}

impl ByteSize for FakeBlock {
    fn byte_size(&self) -> usize {
        self.cells.len() * 4
    }
}

impl FakeDevice {
    /// The digest of the tokens the session has read, in order.
    pub(crate) fn digest(&self) -> u64 {
        self.state().digest
    }

    fn park(&self, first: usize, tokens: usize) -> Result<FakeBlock, Error> {
        let s = self.state();
        if (first + tokens) as u64 > s.position {
            return Err(Error::IdentityMismatch);
        }
        Ok(FakeBlock {
            cells: s.cells[first..first + tokens].to_vec(),
        })
    }
}

impl PrefixDevice for FakeDevice {
    type State = FakeState;
    type Block = FakeBlock;

    fn position(&self) -> Result<u64, Error> {
        Ok(FakeDevice::position(self))
    }

    fn estimate(&self, block_tokens: usize) -> (usize, usize) {
        (100, block_tokens * 4)
    }

    fn park_state(&mut self) -> Result<FakeState, Error> {
        let s = self.state();
        Ok(FakeState {
            position: s.position,
            digest: s.digest,
        })
    }

    fn park_block(&mut self, first: usize, tokens: usize) -> Result<FakeBlock, Error> {
        self.park(first, tokens)
    }

    fn park_tail(&mut self, first: usize, tokens: usize) -> Result<FakeBlock, Error> {
        self.park(first, tokens)
    }

    fn import(&mut self, state: &FakeState, blocks: &[(usize, &FakeBlock)]) -> Result<(), Error> {
        let mut s = self.state();
        for (index, block) in blocks {
            s.cells[index * GRID..index * GRID + block.cells.len()].copy_from_slice(&block.cells);
        }
        s.log
            .push(format!("import {} blocks={}", state.position, blocks.len()));
        s.position = state.position;
        s.digest = state.digest;
        Ok(())
    }

    fn restore_draft(&mut self, _: &FakeState, resume: usize) -> Result<(), Error> {
        self.log(format!("draft {resume}"));
        Ok(())
    }

    fn available_memory(&self) -> Option<u64> {
        Some(1 << 40)
    }
}
