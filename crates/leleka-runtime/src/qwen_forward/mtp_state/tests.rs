//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::qwen_forward::session::QwenSession;
fn draft() -> (MtpSession, MtpFrame) {
    let binding = BindingIdentity::test_identity();
    let target = QwenSession::test_session(binding.clone());
    let epoch = Rc::new(Cell::new(0));
    let frame = MtpFrame {
        binding: binding.clone(),
        token: TokenId::new(1, Dimension::new(248320).unwrap()).unwrap(),
        position: Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
        origin: target.target_origin().unwrap(),
        epoch: Rc::clone(&epoch),
        generation: 0,
        depth: 0,
    };
    let draft = MtpSession {
        binding: binding.clone(),
        epoch: Rc::clone(&epoch),
        next_position: 0,
        kv: DenseKv::empty(binding, epoch),
        residual: None,
        target_owner: None,
        retained: Rc::new(Cell::new(0)),
    };
    (draft, frame)
}
fn pending(draft: &MtpSession, frame: &MtpFrame) -> DenseKv {
    draft
        .kv
        .append(
            frame,
            vec![0; HALF_ROW].into_boxed_slice(),
            vec![0; HALF_ROW].into_boxed_slice(),
        )
        .unwrap()
}
// Metadata/lineage tests only: these synthetic sessions do not certify a
// real target producer, CUDA completion or numerical model equivalence.
#[test]
fn first_seed_restore_keeps_real_snapshot_and_original_rollback() {
    for extra_prediction in [false, true] {
        let (mut draft, frame) = draft();
        let mut original = draft.checkpoint().unwrap();
        let initial_cells = Rc::clone(&original.kv.cells);
        let admitted = draft.first_seed_host_charge().unwrap();
        let first = pending(&draft, &frame);
        draft.commit(&frame, first, vec![1.0; 10240].into_boxed_slice()).unwrap();
        let seed = draft.checkpoint_first_seed(admitted).unwrap();
        let seed_cells = Rc::clone(&seed.kv.cells);
        let seed_residual = Rc::clone(seed.residual.as_ref().unwrap());
        if extra_prediction {
            let mut next = frame.clone();
            next.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
            next.depth = 1;
            let tail = pending(&draft, &next);
            draft.commit(&next, tail, vec![2.0; 10240].into_boxed_slice()).unwrap();
        }
        draft.restore_first_seed_checked(&frame, &seed, &mut original).unwrap();
        assert_eq!(draft.next_position, 1);
        assert_eq!(draft.epoch.get(), 1);
        assert_eq!(original.generation, 1);
        assert!(Rc::ptr_eq(&draft.kv.cells, &seed_cells));
        assert!(Rc::ptr_eq(draft.residual.as_ref().unwrap(), &seed_residual));
        let mut restored_frame = frame.clone();
        restored_frame.generation = 1;
        assert!(draft.kv.ring_validate(&restored_frame).is_ok());
        let (keys, values) = draft.kv.window(&restored_frame).unwrap();
        assert_eq!(keys.as_ref(), &[0; HALF_ROW]);
        assert_eq!(values.as_ref(), &[0; HALF_ROW]);
        assert_eq!(draft.kv.produced.as_ref().unwrap().token, frame.token);
        // Seed/other old snapshots remain stale; only coupled original is reminted.
        assert_eq!(draft.restore(&seed), Err(Error::IdentityMismatch));
        draft.restore(&original).unwrap();
        assert_eq!(draft.next_position, 0);
        assert!(Rc::ptr_eq(&draft.kv.cells, &initial_cells));
        assert!(draft.residual.is_none());
        assert!(draft.target_owner.is_none());
        drop(seed);
        drop(original);
        assert_eq!(draft.retained.get(), 0);
    }
}

#[test]
fn first_seed_coupled_refusal_never_remints_or_mutates() {
    for fault in 0..11 {
        let (mut draft, frame) = draft();
        let mut original = draft.checkpoint().unwrap();
        let first = pending(&draft, &frame);
        draft.commit(&frame, first, vec![0.0; 10240].into_boxed_slice()).unwrap();
        let mut seed = draft.checkpoint().unwrap();
        let real_retained = Rc::clone(&seed.retained);
        let mut expected = frame.clone();
        match fault {
            0 => original.generation = 1,
            1 => seed.retained = Rc::new(Cell::new(1)),
            2 => seed.kv.parent = Weak::new(),
            3 => expected.token = TokenId::new(2, Dimension::new(248320).unwrap()).unwrap(),
            4 => original.binding = BindingIdentity::test_identity(),
            5 => seed.next_position = 2,
            6 => {
                let unrelated = pending(&MtpSession {
                    binding: draft.binding.clone(), epoch: Rc::clone(&draft.epoch),
                    next_position: 0, kv: original.kv.clone(), residual: None,
                    target_owner: None, retained: Rc::clone(&draft.retained),
                }, &frame);
                draft.kv = unrelated;
            }
            7 => {
                draft.epoch.set(u64::MAX);
                original.generation = u64::MAX;
                seed.generation = u64::MAX;
                expected.generation = u64::MAX;
                seed.kv.produced.as_mut().unwrap().generation = u64::MAX;
                draft.kv.produced.as_mut().unwrap().generation = u64::MAX;
            }
            8 => seed.epoch = Rc::new(Cell::new(0)),
            9 => expected.origin = QwenSession::test_session(frame.binding.clone()).target_origin().unwrap(),
            10 => {
                let mut invalid = vec![0.0; 10240];
                invalid[10239] = f32::NAN;
                seed.residual = Some(Rc::new(invalid.into_boxed_slice()));
                draft.residual = seed.residual.clone();
            }
            _ => unreachable!(),
        }
        let cells = Rc::clone(&draft.kv.cells);
        let residual = Rc::clone(draft.residual.as_ref().unwrap());
        let generation = draft.epoch.get();
        let original_generation = original.generation;
        let result = draft.restore_first_seed_checked(&expected, &seed, &mut original);
        let expected_error = match fault {
            7 => Error::Overflow,
            10 => Error::NonFinite,
            _ => Error::IdentityMismatch,
        };
        assert_eq!(result, Err(expected_error));
        assert_eq!(draft.epoch.get(), generation);
        assert_eq!(original.generation, original_generation);
        assert_eq!(draft.next_position, 1);
        assert!(Rc::ptr_eq(&draft.kv.cells, &cells));
        assert!(Rc::ptr_eq(draft.residual.as_ref().unwrap(), &residual));
        seed.retained = real_retained;
    }
}

#[test]
fn first_seed_actual_capacity_and_existing_five_checkpoint_cap() {
    let (mut draft, frame) = draft();
    let admitted = draft.first_seed_host_charge().unwrap();
    let first = pending(&draft, &frame);
    draft.commit(&frame, first, vec![0.0; 10240].into_boxed_slice()).unwrap();
    let actual = first_seed_retained_charge(draft.kv.cells.capacity()).unwrap();
    assert!(actual <= admitted);
    assert!(matches!(draft.checkpoint_first_seed(actual - 1), Err(Error::InputAllocation)));
    assert_eq!(draft.retained.get(), 0);
    let mut retained = Vec::new();
    for _ in 0..5 { retained.push(draft.checkpoint_first_seed(actual).unwrap()); }
    assert!(matches!(draft.checkpoint_first_seed(actual), Err(Error::InputAllocation)));
    assert_eq!(draft.retained.get(), 5);
    drop(retained);
    assert_eq!(draft.retained.get(), 0);
    assert_eq!(first_seed_retained_charge(usize::MAX), Err(Error::Overflow));
}

#[test]
fn ring_requires_exact_parent_epoch_and_branch() {
    let (mut draft, frame) = draft();
    let first = pending(&draft, &frame);
    assert!(first.ring_same(&first.clone(), &frame).unwrap());
    draft
        .commit(&frame, first.clone(), vec![0.0; 10240].into_boxed_slice())
        .unwrap();
    let mut next_frame = frame.clone();
    next_frame.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
    let next = pending(&draft, &next_frame);
    assert!(next.ring_append(&first, &next_frame).unwrap());
    let branch = pending(&draft, &next_frame);
    assert!(!branch.ring_same(&next, &next_frame).unwrap());
    assert!(!branch.ring_append(&next, &next_frame).unwrap());
    let mut unrelated = first.clone();
    unrelated.owner = Rc::new(Cell::new(0));
    assert!(!next.ring_append(&unrelated, &next_frame).unwrap());
    draft.epoch.set(1);
    assert_eq!(
        next.ring_validate(&next_frame),
        Err(Error::IdentityMismatch)
    );
    next_frame.generation = 1;
    assert_eq!(
        next.ring_validate(&next_frame),
        Err(Error::IdentityMismatch)
    );
}
#[test]
fn ring_restore_requires_reload_for_old_numerical_mirror() {
    let (mut draft, frame) = draft();
    let first = pending(&draft, &frame);
    draft
        .commit(&frame, first.clone(), vec![0.0; 10240].into_boxed_slice())
        .unwrap();
    let checkpoint = draft.checkpoint().unwrap();
    let mut next_frame = frame.clone();
    next_frame.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
    let second = pending(&draft, &next_frame);
    draft
        .commit(&next_frame, second, vec![0.0; 10240].into_boxed_slice())
        .unwrap();
    draft.restore(&checkpoint).unwrap();
    next_frame.generation = draft.epoch.get();
    let restored = pending(&draft, &next_frame);
    assert!(restored.ring_validate(&next_frame).is_ok());
    assert!(!restored.ring_append(&first, &next_frame).unwrap());
    assert!(!restored.ring_same(&first, &next_frame).unwrap());
}
#[test]
fn ring_parent_is_weak_and_half_cell_refuses_nonfinite() {
    let (draft, frame) = draft();
    let initial = Rc::downgrade(&draft.kv.cells);
    let first = pending(&draft, &frame);
    assert!(first.parent.upgrade().is_some());
    drop(draft);
    assert!(initial.upgrade().is_none());
    assert!(first.parent.upgrade().is_none());
    let mut bad = vec![0_u8; HALF_ROW];
    bad[1] = 0x7c;
    assert_eq!(validate_half(&bad), Err(Error::NonFinite));
}
#[test]
fn mtp_new_pending_token_epoch_and_residual_refuse_atomically() {
    let (mut draft, frame) = draft();
    let stale = pending(&draft, &frame);
    let mut wrong = frame.clone();
    wrong.token = TokenId::new(2, Dimension::new(248320).unwrap()).unwrap();
    assert_eq!(
        draft.commit(&wrong, stale.clone(), vec![0.0; 10240].into_boxed_slice()),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(draft.next_position, 0);
    let initial = draft.checkpoint().unwrap();
    draft.restore(&initial).unwrap();
    wrong.generation = 1;
    assert_eq!(
        draft.commit(&wrong, stale, vec![0.0; 10240].into_boxed_slice()),
        Err(Error::IdentityMismatch)
    );
    let fresh = pending(&draft, &wrong);
    let mut invalid = vec![0.0; 10240];
    invalid[10239] = f32::NAN;
    assert_eq!(
        draft.commit(&wrong, fresh.clone(), invalid.into_boxed_slice()),
        Err(Error::NonFinite)
    );
    assert_eq!(draft.next_position, 0);
    assert!(draft.residual.is_none());
    draft
        .commit(&wrong, fresh, vec![0.0; 10240].into_boxed_slice())
        .unwrap();
    assert_eq!(draft.next_position, 1);
    assert_eq!(draft.residual.as_ref().unwrap().len(), 10240);
}
#[test]
fn mtp_new_checkpoint_cap_and_current_target_prefix() {
    let (draft, frame) = draft();
    let identity = frame.binding.clone();
    let mut target = QwenSession::test_session(identity);
    let mut other = frame.clone();
    other.origin = target.target_origin().unwrap();
    assert!(!other.same(&frame));
    let prior = target.checkpoint().unwrap();
    let old = other.clone();
    target.restore_checkpoint(&prior).unwrap();
    other.origin = target.target_origin().unwrap();
    assert!(!other.same(&old));
    let mut retained = Vec::new();
    for _ in 0..5 {
        retained.push(draft.checkpoint().unwrap());
    }
    assert!(matches!(draft.checkpoint(), Err(Error::InputAllocation)));
    retained.pop();
    assert!(draft.checkpoint().is_ok());
}
