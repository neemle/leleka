//! Window and final-candidate checks of a staged `ReadyMtpKvPrefill`, split out of its publication certificate.
use super::{Error, MtpFrame, MtpSession, QwenChunkTxn, Rc, ReadyMtpKvPrefill, Result, WINDOW, mtp};
use crate::qwen_forward::session::chunk::ChunkRowResidual;

impl ReadyMtpKvPrefill<'_, '_> {
    pub(super) fn validate_window(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()> {
        if self.start != self.owner.covered
            || txn.start_position() != self.start as u64
            || txn.end_position() != self.end as u64
            || txn.rows().len() != self.end - self.start
        {
            return Err(Error::IdentityMismatch);
        }
        for (index, row) in txn.rows().iter().enumerate() {
            self.validate_row_at(txn, index, row)?;
        }
        Ok(())
    }
    fn validate_row_at(&self, txn: &QwenChunkTxn<'_, '_>, index: usize, row: &ChunkRowResidual) -> Result<()> {
        let global = self.start.checked_add(index).ok_or(Error::Overflow)?;
        let (token, position, next, _) = txn.validate_row(row)?;
        if position.get() != global as u64
            || token != self.owner.tokens[global]
            || next != self.owner.tokens.get(global + 1).copied()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn validate_final(&self, txn: &QwenChunkTxn<'_, '_>) -> Result<()> {
        match (&self.full, self.owner.tokens.len()) {
            (Some(candidate), length) if length > 1 => self.validate_full(candidate, length, txn),
            _ => Err(Error::IdentityMismatch),
        }
    }
    fn validate_full(&self, candidate: &MtpSession, length: usize, txn: &QwenChunkTxn<'_, '_>) -> Result<()> {
        let expected = (length - 1) as u64;
        if self.candidate_foreign(candidate, length, expected) {
            return Err(Error::IdentityMismatch);
        }
        let frame = candidate.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        frame.validate(self.binding, txn.original_session()?)?;
        candidate.kv.ring_validate(frame)?;
        Self::validate_full_frame(candidate, frame, expected, txn)
    }
    fn candidate_foreign(&self, candidate: &MtpSession, length: usize, expected: u64) -> bool {
        candidate.next_position != expected
            || candidate.kv.next_position != expected
            || candidate.kv.cells.len() != (length - 1).min(WINDOW)
            || !Rc::ptr_eq(&candidate.epoch, &self.owner.epoch)
            || !Rc::ptr_eq(&candidate.kv.owner, &self.owner.epoch)
            || !candidate.binding.matches(&self.owner.binding)
            || !candidate.kv.binding.matches(&self.owner.binding)
    }
    fn validate_full_frame(
        candidate: &MtpSession,
        frame: &MtpFrame,
        expected: u64,
        txn: &QwenChunkTxn<'_, '_>,
    ) -> Result<()> {
        if frame.position.get() + 1 != expected
            || !frame.origin.same_prefix(&txn.original_session()?.target_origin()?)
            || candidate.target_owner.as_ref().is_none_or(|o| !o.same_prefix(&frame.origin))
        {
            return Err(Error::IdentityMismatch);
        }
        mtp::validate_values(candidate.residual.as_ref().ok_or(Error::IdentityMismatch)?, 10240)
    }
}
