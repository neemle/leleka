//! Staging of a draft chunk branch over an actual bounded target chunk: `MtpSession::stage_chunk` forks a private
//! candidate, and `MtpChunkStage` validates its anchor and lineage and publishes it once. The live draft stays
//! borrowed until the joint target and draft publication, so a failed chunk leaves it unchanged; also checks the
//! chunk end position against its limit.

use super::{
    Error, ModelBinding, MtpChunkStage, MtpSession, Position, QwenChunkTxn, QwenSession, Rc, Result, TargetStepOrigin,
    ValidatedWarmEnd,
};

pub(super) fn checked_chunk_end(start: u64, rows: usize, limit: usize, serving_cells: u64) -> Result<u64> {
    if !matches!(limit, 64 | 256) || rows == 0 || rows > limit {
        return Err(Error::IdentityMismatch);
    }
    let end = start.checked_add(u64::try_from(rows).map_err(|_| Error::Overflow)?).ok_or(Error::Overflow)?;
    if end > serving_cells {
        return Err(Error::InvalidPosition);
    }
    Ok(end)
}
impl ValidatedWarmEnd {
    pub(super) fn from_txn(txn: &QwenChunkTxn<'_, '_>, serving_cells: u64) -> Result<Self> {
        let start = txn.start_position();
        let rows = txn.rows();
        let end = checked_chunk_end(start, rows.len(), txn.warm_row_limit(), serving_cells)?;
        if end != txn.end_position() {
            return Err(Error::IdentityMismatch);
        }
        let mut warm_end = end;
        for (index, row) in rows.iter().enumerate() {
            let (_, position, next, _) = txn.validate_row(row)?;
            if position.get() != start.checked_add(index as u64).ok_or(Error::Overflow)? {
                return Err(Error::IdentityMismatch);
            }
            if next.is_none() {
                if index + 1 != rows.len() {
                    return Err(Error::IdentityMismatch);
                }
                warm_end = position.get();
            }
        }
        Ok(Self(warm_end))
    }
}

impl MtpSession {
    pub(in crate::qwen_forward) fn stage_chunk<'a>(
        &'a mut self,
        binding: &ModelBinding,
        txn: &QwenChunkTxn<'_, '_>,
    ) -> Result<MtpChunkStage<'a>> {
        let bound = ValidatedWarmEnd::from_txn(txn, binding.input_constants().bound_cells())?;
        let target = txn.original_session()?;
        let start = Position::new(txn.start_position(), crate::qwen_forward::contract::position_dimension())?;
        binding
            .mtp_weights()
            .map_err(super::super::super::binding_error)?
            .validate_binding(binding)
            .map_err(super::super::super::binding_error)?;
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let anchor = target.target_origin()?;
        self.stage_chunk_with_end(target, anchor, start, bound)
    }

    // Existing pure owner/refusal fixtures retain their Native64 bound.
    #[cfg(test)]
    pub(super) fn stage_chunk_bound<'a>(
        &'a mut self,
        target: &QwenSession<'_>,
        anchor: TargetStepOrigin,
        start: Position,
    ) -> Result<MtpChunkStage<'a>> {
        let end = checked_chunk_end(start.get(), 64, 64, 262_144)?;
        self.stage_chunk_with_end(target, anchor, start, ValidatedWarmEnd(end))
    }
    pub(super) fn stage_chunk_with_end<'a>(
        &'a mut self,
        target: &QwenSession<'_>,
        anchor: TargetStepOrigin,
        start: Position,
        bound: ValidatedWarmEnd,
    ) -> Result<MtpChunkStage<'a>> {
        anchor.validate(target)?;
        self.admit_chunk_start(start.get(), &anchor)?;
        self.admit_chunk_residual()?;
        let generation = self.epoch.get();
        let candidate = self.fork_candidate();
        Ok(MtpChunkStage {
            original: self,
            candidate,
            anchor,
            generation,
            start_position: start.get(),
            max_position: bound.0,
        })
    }
    fn admit_chunk_start(&self, start: u64, anchor: &TargetStepOrigin) -> Result<()> {
        if start != self.next_position
            || self.kv.next_position != self.next_position
            || !self.binding.matches(&self.kv.binding)
            || !Rc::ptr_eq(&self.epoch, &self.kv.owner)
            || self.kv.cells.len()
                != usize::try_from(self.next_position).map_err(|_| Error::Overflow)?.min(super::super::WINDOW)
            || self.target_owner.as_ref().is_some_and(|old| !old.same_branch(anchor))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn admit_chunk_residual(&self) -> Result<()> {
        match (&self.residual, self.next_position) {
            (None, 0) => {}
            (Some(residual), position) if position > 0 => {
                super::super::super::validate_values(residual, 10240)?;
            }
            _ => return Err(Error::IdentityMismatch),
        }
        Ok(())
    }
    // Immutable cell payloads are shared. Only the candidate's vector and
    // subsequent pending KV/residual change; the original remains borrowed.
    fn fork_candidate(&self) -> MtpSession {
        MtpSession {
            binding: self.binding.clone(),
            epoch: Rc::clone(&self.epoch),
            next_position: self.next_position,
            kv: self.kv.clone(),
            residual: self.residual.clone(),
            target_owner: self.target_owner.clone(),
            retained: Rc::clone(&self.retained),
        }
    }
}

impl MtpChunkStage<'_> {
    pub(in crate::qwen_forward) fn validate_anchor(
        &self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
    ) -> Result<()> {
        self.anchor.validate(target)?;
        if self.lineage_mismatch(binding) || self.position_mismatch() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    fn lineage_mismatch(&self, binding: &ModelBinding) -> bool {
        !self.original.binding.matches(&binding.identity())
            || !self.candidate.binding.matches(&self.original.binding)
            || self.original.epoch.get() != self.generation
            || !Rc::ptr_eq(&self.original.epoch, &self.candidate.epoch)
            || !Rc::ptr_eq(&self.original.retained, &self.candidate.retained)
    }

    fn position_mismatch(&self) -> bool {
        self.original.next_position != self.start_position
            || self.original.kv.next_position != self.start_position
            || self.candidate.next_position < self.start_position
            || self.candidate.next_position > self.max_position
    }

    // Only the enclosing actual chunk warmer may compute a new candidate.
    // Its caller must first validate the sealed complete ChunkRowResidual.
    pub(in crate::qwen_forward) fn candidate(&self) -> &MtpSession {
        &self.candidate
    }
    pub(in crate::qwen_forward) fn candidate_mut(&mut self) -> &mut MtpSession {
        &mut self.candidate
    }
    pub(in crate::qwen_forward) fn anchor(&self) -> &TargetStepOrigin {
        &self.anchor
    }
    pub(in crate::qwen_forward) fn next_position(&self) -> u64 {
        self.candidate.next_position
    }

    pub(in crate::qwen_forward) fn validate_completed(
        &self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
        end: u64,
    ) -> Result<()> {
        self.validate_anchor(binding, target)?;
        if self.completed_foreign(end)? {
            return Err(Error::IdentityMismatch);
        }
        if end > self.start_position {
            self.validate_completed_frame(binding, target, end)?;
        }
        Ok(())
    }
    fn completed_foreign(&self, end: u64) -> Result<bool> {
        Ok(end < self.start_position
            || end > self.max_position
            || self.candidate.next_position != end
            || self.candidate.kv.next_position != end
            || self.candidate.kv.cells.len()
                != usize::try_from(end).map_err(|_| Error::Overflow)?.min(super::super::WINDOW)
            || !Rc::ptr_eq(&self.candidate.kv.owner, &self.candidate.epoch)
            || !self.candidate.kv.binding.matches(&self.original.binding))
    }
    fn validate_completed_frame(&self, binding: &ModelBinding, target: &QwenSession<'_>, end: u64) -> Result<()> {
        let frame = self.candidate.kv.produced.as_ref().ok_or(Error::IdentityMismatch)?;
        frame.validate(binding, target)?;
        if frame.position.get().checked_add(1) != Some(end)
            || !frame.origin.same_prefix(&self.anchor)
            || self.candidate.target_owner.as_ref().is_none_or(|owner| !owner.same_prefix(&self.anchor))
        {
            return Err(Error::IdentityMismatch);
        }
        super::super::super::validate_values(self.candidate.residual.as_ref().ok_or(Error::IdentityMismatch)?, 10240)
    }

    /// Called only by ReadyMtpChunk's sealed joint-publication implementation,
    /// after target and draft validation AND CUDA completion have succeeded.
    /// All assignments are infallible and preserve epoch/checkpoint identity.
    pub(in crate::qwen_forward) fn publish(self) {
        self.original.next_position = self.candidate.next_position;
        self.original.kv = self.candidate.kv;
        self.original.residual = self.candidate.residual;
        self.original.target_owner = self.candidate.target_owner;
    }
}
