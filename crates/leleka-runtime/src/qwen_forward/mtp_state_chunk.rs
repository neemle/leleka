//! Private draft branch for an actual bounded target chunk.
//! The current target prefix remains unchanged until joint publication.
//! No checkpoint rewind, target position mutation, or prediction is fabricated.
use super::{Error, MtpSession, Rc, Result, TargetStepOrigin};
use crate::model_binding::qwen4exp_input::ModelBinding;
use crate::qwen_forward::{
    contract::{Dimension, Position},
    session::{QwenSession, chunk::QwenChunkTxn},
};

pub(in crate::qwen_forward) struct MtpChunkStage<'a> {
    original: &'a mut MtpSession,
    candidate: MtpSession,
    anchor: TargetStepOrigin,
    generation: u64,
    start_position: u64,
    max_position: u64,
}

// A production bound can only be minted by validating the same completed
// transaction's closed policy, actual row count and sealed row witnesses.
struct ValidatedWarmEnd(u64);
fn checked_chunk_end(start: u64, rows: usize, limit: usize) -> Result<u64> {
    if !matches!(limit, 64 | 256) || rows == 0 || rows > limit {
        return Err(Error::IdentityMismatch);
    }
    let end = start
        .checked_add(u64::try_from(rows).map_err(|_| Error::Overflow)?)
        .ok_or(Error::Overflow)?;
    if end > crate::qwen_forward::contract::serving_cells() {
        return Err(Error::InvalidPosition);
    }
    Ok(end)
}
impl ValidatedWarmEnd {
    fn from_txn(txn: &QwenChunkTxn<'_, '_>) -> Result<Self> {
        let start = txn.start_position();
        let rows = txn.rows();
        let end = checked_chunk_end(start, rows.len(), txn.warm_row_limit())?;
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
        let bound = ValidatedWarmEnd::from_txn(txn)?;
        let target = txn.original_session()?;
        let start = Position::new(txn.start_position(), crate::qwen_forward::contract::position_dimension())?;
        binding
            .mtp_weights()
            .map_err(super::super::binding_error)?
            .validate_binding(binding)
            .map_err(super::super::binding_error)?;
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let anchor = target.target_origin()?;
        self.stage_chunk_with_end(target, anchor, start, bound)
    }

    // Existing pure owner/refusal fixtures retain their Native64 bound.
    #[cfg(test)]
    fn stage_chunk_bound<'a>(
        &'a mut self,
        target: &QwenSession<'_>,
        anchor: TargetStepOrigin,
        start: Position,
    ) -> Result<MtpChunkStage<'a>> {
        let end = checked_chunk_end(start.get(), 64, 64)?;
        self.stage_chunk_with_end(target, anchor, start, ValidatedWarmEnd(end))
    }
    fn stage_chunk_with_end<'a>(
        &'a mut self,
        target: &QwenSession<'_>,
        anchor: TargetStepOrigin,
        start: Position,
        bound: ValidatedWarmEnd,
    ) -> Result<MtpChunkStage<'a>> {
        anchor.validate(target)?;
        if start.get() != self.next_position
            || self.kv.next_position != self.next_position
            || !self.binding.matches(&self.kv.binding)
            || !Rc::ptr_eq(&self.epoch, &self.kv.owner)
            || self.kv.cells.len()
                != usize::try_from(self.next_position)
                    .map_err(|_| Error::Overflow)?
                    .min(super::WINDOW)
            || self
                .target_owner
                .as_ref()
                .is_some_and(|old| !old.same_branch(&anchor))
        {
            return Err(Error::IdentityMismatch);
        }
        match (&self.residual, self.next_position) {
            (None, 0) => {}
            (Some(residual), position) if position > 0 => {
                super::super::validate_values(residual, 10240)?;
            }
            _ => return Err(Error::IdentityMismatch),
        }
        let generation = self.epoch.get();
        // Immutable cell payloads are shared. Only the candidate's vector and
        // subsequent pending KV/residual change; the original remains borrowed.
        let candidate = MtpSession {
            binding: self.binding.clone(),
            epoch: Rc::clone(&self.epoch),
            next_position: self.next_position,
            kv: self.kv.clone(),
            residual: self.residual.clone(),
            target_owner: self.target_owner.clone(),
            retained: Rc::clone(&self.retained),
        };
        Ok(MtpChunkStage {
            original: self,
            candidate,
            anchor,
            generation,
            start_position: start.get(),
            max_position: bound.0,
        })
    }
}

impl MtpChunkStage<'_> {
    pub(in crate::qwen_forward) fn validate_anchor(
        &self,
        binding: &ModelBinding,
        target: &QwenSession<'_>,
    ) -> Result<()> {
        self.anchor.validate(target)?;
        if !self.original.binding.matches(&binding.identity())
            || !self.candidate.binding.matches(&self.original.binding)
            || self.original.epoch.get() != self.generation
            || !Rc::ptr_eq(&self.original.epoch, &self.candidate.epoch)
            || !Rc::ptr_eq(&self.original.retained, &self.candidate.retained)
            || self.original.next_position != self.start_position
            || self.original.kv.next_position != self.start_position
            || self.candidate.next_position < self.start_position
            || self.candidate.next_position > self.max_position
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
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
        if end < self.start_position
            || end > self.max_position
            || self.candidate.next_position != end
            || self.candidate.kv.next_position != end
            || self.candidate.kv.cells.len()
                != usize::try_from(end)
                    .map_err(|_| Error::Overflow)?
                    .min(super::WINDOW)
            || !Rc::ptr_eq(&self.candidate.kv.owner, &self.candidate.epoch)
            || !self.candidate.kv.binding.matches(&self.original.binding)
        {
            return Err(Error::IdentityMismatch);
        }
        if end > self.start_position {
            let frame = self
                .candidate
                .kv
                .produced
                .as_ref()
                .ok_or(Error::IdentityMismatch)?;
            frame.validate(binding, target)?;
            if frame.position.get().checked_add(1) != Some(end)
                || !frame.origin.same_prefix(&self.anchor)
                || self
                    .candidate
                    .target_owner
                    .as_ref()
                    .is_none_or(|owner| !owner.same_prefix(&self.anchor))
            {
                return Err(Error::IdentityMismatch);
            }
            super::super::validate_values(
                self.candidate
                    .residual
                    .as_ref()
                    .ok_or(Error::IdentityMismatch)?,
                10240,
            )?;
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_binding::qwen4exp_input::BindingIdentity;
    use crate::qwen_forward::{
        contract::{Dimension, TokenId},
        mtp::MtpFrame,
    };
    use std::cell::Cell;

    fn owners() -> (QwenSession<'static>, MtpSession) {
        let binding = BindingIdentity::test_identity();
        let target = QwenSession::test_session(binding.clone());
        let epoch = Rc::new(Cell::new(0));
        let draft = MtpSession {
            binding: binding.clone(),
            epoch: Rc::clone(&epoch),
            next_position: 0,
            kv: super::super::DenseKv::empty(binding, epoch),
            residual: None,
            target_owner: None,
            retained: Rc::new(Cell::new(0)),
        };
        (target, draft)
    }

    #[test]
    fn exact_transaction_row_bounds_preserve_native64_and_admit_outer256() {
        assert_eq!(checked_chunk_end(170000, 64, 64), Ok(170064));
        assert_eq!(
            checked_chunk_end(170000, 65, 64),
            Err(Error::IdentityMismatch)
        );
        for rows in [64, 65, 256] {
            assert_eq!(
                checked_chunk_end(190000, rows, 256),
                Ok(190000 + rows as u64)
            );
        }
        assert_eq!(
            checked_chunk_end(190000, 257, 256),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(checked_chunk_end(0, 0, 64), Err(Error::IdentityMismatch));
        assert_eq!(checked_chunk_end(0, 65, 65), Err(Error::IdentityMismatch));
        assert_eq!(checked_chunk_end(u64::MAX, 1, 64), Err(Error::Overflow));
        assert_eq!(checked_chunk_end(262080, 64, 64), Ok(262144));
        assert_eq!(
            checked_chunk_end(262081, 64, 64),
            Err(Error::InvalidPosition)
        );
    }

    #[test]
    fn chunk_bound_does_not_authorize_a_foreign_target_owner() {
        let (target, mut draft) = owners();
        let (foreign, _) = owners();
        let foreign_anchor = foreign.target_origin().unwrap();
        let cells = Rc::clone(&draft.kv.cells);
        let epoch = Rc::clone(&draft.epoch);
        assert!(matches!(
            draft.stage_chunk_bound(
                &target,
                foreign_anchor,
                Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap()
            ),
            Err(Error::IdentityMismatch)
        ));
        assert!(Rc::ptr_eq(&draft.kv.cells, &cells));
        assert!(Rc::ptr_eq(&draft.epoch, &epoch));
        assert_eq!(draft.next_position, 0);
        assert!(draft.residual.is_none());
    }

    #[test]
    fn chunk_abort_keeps_actual_original_draft_cells_epoch_and_checkpoints() {
        let (target, mut draft) = owners();
        let checkpoint = draft.checkpoint().unwrap();
        let original_cells = Rc::clone(&draft.kv.cells);
        let original_epoch = Rc::clone(&draft.epoch);
        let retained = draft.retained.get();
        let anchor = target.target_origin().unwrap();
        {
            let mut stage = draft
                .stage_chunk_bound(
                    &target,
                    anchor.clone(),
                    Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
                )
                .unwrap();
            let frame = MtpFrame {
                binding: stage.candidate.binding.clone(),
                token: TokenId::new(1, Dimension::new(248320).unwrap()).unwrap(),
                position: Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
                origin: anchor,
                epoch: Rc::clone(&stage.candidate.epoch),
                generation: 0,
                depth: 0,
            };
            let pending = stage
                .candidate
                .kv
                .append(
                    &frame,
                    vec![0; 1024].into_boxed_slice(),
                    vec![0; 1024].into_boxed_slice(),
                )
                .unwrap();
            let mut invalid = vec![0.0; 10240];
            invalid[10239] = f32::NAN;
            assert_eq!(
                stage
                    .candidate
                    .commit(&frame, pending.clone(), invalid.into_boxed_slice()),
                Err(Error::NonFinite)
            );
            assert_eq!(stage.candidate.next_position, 0);
            stage
                .candidate
                .commit(&frame, pending, vec![0.0; 10240].into_boxed_slice())
                .unwrap();
            assert_eq!(stage.candidate.next_position, 1);
            assert_eq!(stage.original.next_position, 0);
            assert!(stage.original.residual.is_none());
            assert!(Rc::ptr_eq(&stage.original.kv.cells, &original_cells));
            // Drop the actual successfully computed private branch without
            // publication, as required by a later target-stage failure.
        }
        assert_eq!(draft.next_position, 0);
        assert!(draft.residual.is_none());
        assert!(Rc::ptr_eq(&draft.kv.cells, &original_cells));
        assert!(Rc::ptr_eq(&draft.epoch, &original_epoch));
        assert_eq!(draft.epoch.get(), 0);
        assert_eq!(draft.retained.get(), retained);
        // The original checkpoint is still genuine and usable; merely
        // preparing/aborting a chunk did not perform a rewind/epoch increment.
        draft.restore(&checkpoint).unwrap();
        assert_eq!(draft.next_position, 0);
    }

    #[test]
    fn chunk_fork_refuses_incoherent_kv_and_mismatched_start_before_mutation() {
        let (target, mut draft) = owners();
        let anchor = target.target_origin().unwrap();
        assert!(matches!(
            draft.stage_chunk_bound(
                &target,
                anchor.clone(),
                Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap()
            ),
            Err(Error::IdentityMismatch)
        ));
        assert_eq!(draft.next_position, 0);
        draft.kv.next_position = 1;
        assert!(matches!(
            draft.stage_chunk_bound(
                &target,
                anchor,
                Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap()
            ),
            Err(Error::IdentityMismatch)
        ));
        assert_eq!(draft.next_position, 0);
        assert!(draft.residual.is_none());
    }
}

/// Immutable numerical observation only; never a checkpoint/restore/source.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(in crate::qwen_forward) struct MtpChunkNumericSnapshot {
    binding: crate::model_binding::qwen4exp_input::BindingIdentity,
    next_position: u64,
    cells: Rc<Vec<Rc<super::CellPair>>>,
    residual: Option<Rc<Box<[f32]>>>,
}
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl MtpSession {
    pub(in crate::qwen_forward) fn test_chunk_snapshot(&self) -> MtpChunkNumericSnapshot {
        MtpChunkNumericSnapshot {
            binding: self.binding.clone(),
            next_position: self.next_position,
            cells: Rc::clone(&self.kv.cells),
            residual: self.residual.clone(),
        }
    }
    pub(in crate::qwen_forward) fn test_chunk_eq(
        &self,
        expected: &MtpChunkNumericSnapshot,
    ) -> bool {
        self.binding.matches(&expected.binding)
            && self.next_position == expected.next_position
            && self.kv.next_position == expected.next_position
            && self.kv.cells.len() == expected.cells.len()
            && self
                .kv
                .cells
                .iter()
                .zip(expected.cells.iter())
                .all(|(a, b)| a.key == b.key && a.value == b.value)
            && match (&self.residual, &expected.residual) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.len() == b.len()
                        && a.iter()
                            .zip(b.iter())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                }
                _ => false,
            }
    }
}

#[cfg(test)]
mod branch_refusal {
    use super::super::{Cell, DenseKv};
    use super::*;
    use crate::model_binding::qwen4exp_input::BindingIdentity;
    #[test]
    fn chunk_stale_target_generation_refuses_even_at_same_numeric_start() {
        let binding = BindingIdentity::test_identity();
        let mut target = QwenSession::test_session(binding.clone());
        let old = target.target_origin().unwrap();
        let checkpoint = target.checkpoint().unwrap();
        let epoch = Rc::new(Cell::new(0));
        let mut draft = MtpSession {
            binding: binding.clone(),
            kv: DenseKv::empty(binding, Rc::clone(&epoch)),
            epoch,
            next_position: 0,
            residual: None,
            target_owner: Some(old),
            retained: Rc::new(Cell::new(0)),
        };
        // Actual checked restore advances the genuine generation while retaining
        // position zero; same numeric position does not repair stale authority.
        target.restore_checkpoint(&checkpoint).unwrap();
        let current = target.target_origin().unwrap();
        assert!(matches!(
            draft.stage_chunk_bound(
                &target,
                current,
                Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap()
            ),
            Err(Error::IdentityMismatch)
        ));
        assert_eq!(draft.next_position, 0);
        assert!(draft.kv.cells.is_empty());
    }
}
