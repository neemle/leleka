//! Read accessors of a finished MTP draft (ids, probabilities, count, positions, snapshot) and the check that it is
//! still the current snapshot of the ring it was drafted on.

use super::{CompletedOriginalMtpDraft, Error, MtpInt8Snapshot, MtpOriginalInt8, Rc, Result};

impl CompletedOriginalMtpDraft<'_> {
    pub fn ids(&self) -> &[i32] {
        &self.ids[..self.count]
    }
    pub fn probabilities(&self) -> &[f32] {
        &self.probabilities[..self.count]
    }
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn final_snapshot(&self) -> &MtpInt8Snapshot {
        &self.snapshot
    }
    pub fn first_position(&self) -> usize {
        self.first
    }
    pub fn accepted_row(&self) -> usize {
        self.accepted_row
    }
    pub fn validate_current(&self, ring: &MtpOriginalInt8<'_>) -> Result<()> {
        self.window.validate_context(ring.context)?;
        ring.validate_snapshot(&self.snapshot)?;
        if ring.generation != self.generation
            || !ring.current.as_ref().is_some_and(|s| Rc::ptr_eq(&s.0, &self.snapshot.0))
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}
