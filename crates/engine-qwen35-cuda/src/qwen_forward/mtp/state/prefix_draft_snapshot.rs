//! Test-only snapshot of the draft state after a target prefix, with its numeric comparison and retained size, and
//! the admission checks of its owner and frame. Also keeps the live-checkpoint count honest: dropping an
//! `MtpCheckpoint` releases its slot against the cap.

use super::{CellPair, Error, HALF_ROW, MtpCheckpoint, MtpFrame, Rc, Result};
#[cfg(all(test, target_arch = "x86_64"))]
use super::PrefixDraftSnapshot;
#[cfg(test)]
use super::{ModelBinding, MtpSession};

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl PrefixDraftSnapshot {
    pub(crate) fn has_prefix(&self, next_position: u64, last_frame_token: u32) -> bool {
        self.next_position == next_position
            && self.last_frame_position.checked_add(1) == Some(next_position)
            && self.last_frame_token == last_frame_token
            && self.last_frame_depth == 0
    }
    pub(crate) fn numeric_eq(&self, other: &Self) -> bool {
        self.binding.matches(&other.binding)
            && self.next_position == other.next_position
            && self.last_frame_position == other.last_frame_position
            && self.last_frame_token == other.last_frame_token
            && self.last_frame_depth == other.last_frame_depth
            && self.keys == other.keys
            && self.values == other.values
            && self.residual == other.residual
    }
    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        std::mem::size_of::<Self>()
            .checked_add(self.keys.len())?
            .checked_add(self.values.len())?
            .checked_add(self.residual.len().checked_mul(4)?)
    }
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MtpSession {
    pub(in crate::qwen_forward) fn test_prefix_snapshot(
        &self,
        binding: &ModelBinding,
        current: &MtpFrame,
    ) -> Result<PrefixDraftSnapshot> {
        self.validate_frame(current)?;
        self.admit_snapshot_owner(binding, current)?;
        let produced = self.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        self.admit_snapshot_frame(produced, current)?;
        // This window validates every actual immutable FP16 cell and complete extent.
        let (keys, values) = self.kv.window(produced)?;
        let residual = self.residual.as_ref().ok_or(Error::IdentityMismatch)?;
        super::super::validate_values(residual, 10240)?;
        Ok(PrefixDraftSnapshot {
            binding: self.binding.clone(),
            next_position: self.next_position,
            last_frame_position: produced.position.get(),
            last_frame_token: produced.token.get(),
            last_frame_depth: produced.depth,
            keys,
            values,
            residual: residual.iter().map(|value| value.to_bits()).collect(),
        })
    }
    fn admit_snapshot_owner(&self, binding: &ModelBinding, current: &MtpFrame) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !self.kv.binding.matches(&self.binding)
            || !Rc::ptr_eq(&self.kv.owner, &self.epoch)
            || self.kv.next_position != self.next_position
            || self.next_position == 0
            || self.next_position > crate::qwen_forward::contract::serving_cells()
            || self.target_owner.as_ref().is_none_or(|old| !old.same_session(&current.origin))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn admit_snapshot_frame(&self, produced: &MtpFrame, current: &MtpFrame) -> Result<()> {
        if !produced.binding.matches(&self.binding)
            || !Rc::ptr_eq(&produced.epoch, &self.epoch)
            || produced.generation != self.epoch.get()
            || !produced.origin.same_session(&current.origin)
            || produced.position.get().checked_add(1) != Some(self.next_position)
            || produced.depth != 0
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

pub(super) fn first_seed_retained_charge(cells: usize) -> Result<usize> {
    cells
        .checked_mul(std::mem::size_of::<Rc<CellPair>>())
        .and_then(|n| n.checked_add(10240 * 4 + 2 * HALF_ROW))
        .and_then(|n| n.checked_add(std::mem::size_of::<MtpCheckpoint>()))
        .and_then(|n| n.checked_add(std::mem::size_of::<MtpFrame>() + 1024))
        .ok_or(Error::Overflow)
}
impl Drop for MtpCheckpoint {
    fn drop(&mut self) {
        self.retained.set(self.retained.get() - 1);
    }
}
