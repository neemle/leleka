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

#[path = "mtp_state_chunk/checked_chunk_end_fn.rs"]
mod checked_chunk_end_fn;
#[allow(unused_imports)]
use checked_chunk_end_fn::checked_chunk_end;
#[path = "mtp_state_chunk/impl_mtpsession.rs"]
mod impl_mtpsession;
