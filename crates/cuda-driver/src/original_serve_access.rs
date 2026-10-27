//! Read access the runtime needs to turn a verifier's accepted-prefix commit into session lineage.
//!
//! The verifier QSA journal owns the twelve resident index images and the twelve mapped K/V journals for
//! the whole decode phase. After the commit event completed, the session must record where each of them
//! now ends (an index checkpoint and a mapped prefix). Neither read mutates the journal or mints an
//! append/copy capability; both refuse while a window is armed (uncommitted).
use crate::{Error, OriginalQsaMappedPrefix, OriginalVerifyQsaJournal, Result};

impl<'ctx> OriginalVerifyQsaJournal<'_, 'ctx> {
    /// The mapped K/V prefix of one resident QSA layer (`0..12`) after a committed window.
    pub fn committed_mapped_prefix(&self, layer: usize) -> Result<OriginalQsaMappedPrefix> {
        if layer >= 12 {
            return Err(Error::InvalidQwenShape);
        }
        self.with_committed_mapped(layer, |journal| journal.current_prefix())
    }
}
