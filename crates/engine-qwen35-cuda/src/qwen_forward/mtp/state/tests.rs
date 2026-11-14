//! Pins the draft state rules: first-seed restore keeps the real snapshot and rolls back to the original, a coupled
//! refusal never re-mints or mutates, ring operations need the exact parent epoch and branch, and a new pending
//! token, epoch or residual is refused atomically. Metadata and lineage only, not a CUDA or numerical proof.

use super::{
    BindingIdentity, Cell, CellPair, DenseKv, Dimension, Error, HALF_ROW, MtpCheckpoint, MtpFrame, MtpSession,
    Position, Rc, TokenId, Weak, first_seed_retained_charge, validate_half,
};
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
    draft.kv.append(frame, vec![0; HALF_ROW].into_boxed_slice(), vec![0; HALF_ROW].into_boxed_slice()).unwrap()
}
struct SeedRestore {
    seed: MtpCheckpoint,
    original: MtpCheckpoint,
    frame: MtpFrame,
    draft: MtpSession,
    initial_cells: Rc<Vec<Rc<CellPair>>>,
    seed_cells: Rc<Vec<Rc<CellPair>>>,
    seed_residual: Rc<Box<[f32]>>,
}

fn arrange_first_seed(extra_prediction: bool) -> SeedRestore {
    let (mut draft, frame) = draft();
    let original = draft.checkpoint().unwrap();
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
    SeedRestore { seed, original, frame, draft, initial_cells, seed_cells, seed_residual }
}

fn assert_first_seed_restored(s: &SeedRestore) {
    assert_eq!(s.draft.next_position, 1);
    assert_eq!(s.draft.epoch.get(), 1);
    assert_eq!(s.original.generation, 1);
    assert!(Rc::ptr_eq(&s.draft.kv.cells, &s.seed_cells));
    assert!(Rc::ptr_eq(s.draft.residual.as_ref().unwrap(), &s.seed_residual));
    let mut restored_frame = s.frame.clone();
    restored_frame.generation = 1;
    assert!(s.draft.kv.ring_validate(&restored_frame).is_ok());
    let (keys, values) = s.draft.kv.window(&restored_frame).unwrap();
    assert_eq!(keys.as_ref(), &[0; HALF_ROW]);
    assert_eq!(values.as_ref(), &[0; HALF_ROW]);
    assert_eq!(s.draft.kv.produced.as_ref().unwrap().token, s.frame.token);
}

fn assert_original_rolls_back(mut s: SeedRestore) {
    // Seed/other old snapshots remain stale; only coupled original is reminted.
    assert_eq!(s.draft.restore(&s.seed), Err(Error::IdentityMismatch));
    s.draft.restore(&s.original).unwrap();
    assert_eq!(s.draft.next_position, 0);
    assert!(Rc::ptr_eq(&s.draft.kv.cells, &s.initial_cells));
    assert!(s.draft.residual.is_none());
    assert!(s.draft.target_owner.is_none());
    drop(s.seed);
    drop(s.original);
    assert_eq!(s.draft.retained.get(), 0);
}

// Metadata/lineage tests only: these synthetic sessions do not certify a
// real target producer, CUDA completion or numerical model equivalence.
#[test]
fn first_seed_restore_keeps_real_snapshot_and_original_rollback() {
    for extra_prediction in [false, true] {
        let mut s = arrange_first_seed(extra_prediction);
        s.draft.restore_first_seed_checked(&s.frame, &s.seed, &mut s.original).unwrap();
        assert_first_seed_restored(&s);
        assert_original_rolls_back(s);
    }
}

struct CoupledRefusal {
    expected: MtpFrame,
    seed: MtpCheckpoint,
    original: MtpCheckpoint,
    frame: MtpFrame,
    draft: MtpSession,
    real_retained: Rc<Cell<usize>>,
}

fn arrange_coupled_refusal() -> CoupledRefusal {
    let (mut draft, frame) = draft();
    let original = draft.checkpoint().unwrap();
    let first = pending(&draft, &frame);
    draft.commit(&frame, first, vec![0.0; 10240].into_boxed_slice()).unwrap();
    let seed = draft.checkpoint().unwrap();
    let real_retained = Rc::clone(&seed.retained);
    let expected = frame.clone();
    CoupledRefusal { expected, seed, original, frame, draft, real_retained }
}

fn inject_field_fault(fault: u32, rig: &mut CoupledRefusal) {
    match fault {
        0 => rig.original.generation = 1,
        1 => rig.seed.retained = Rc::new(Cell::new(1)),
        2 => rig.seed.kv.parent = Weak::new(),
        3 => rig.expected.token = TokenId::new(2, Dimension::new(248320).unwrap()).unwrap(),
        4 => rig.original.binding = BindingIdentity::test_identity(),
        5 => rig.seed.next_position = 2,
        _ => unreachable!(),
    }
}

fn inject_unrelated_kv(rig: &mut CoupledRefusal) {
    let unrelated = pending(
        &MtpSession {
            binding: rig.draft.binding.clone(),
            epoch: Rc::clone(&rig.draft.epoch),
            next_position: 0,
            kv: rig.original.kv.clone(),
            residual: None,
            target_owner: None,
            retained: Rc::clone(&rig.draft.retained),
        },
        &rig.frame,
    );
    rig.draft.kv = unrelated;
}

fn inject_generation_overflow(rig: &mut CoupledRefusal) {
    rig.draft.epoch.set(u64::MAX);
    rig.original.generation = u64::MAX;
    rig.seed.generation = u64::MAX;
    rig.expected.generation = u64::MAX;
    rig.seed.kv.produced.as_mut().unwrap().generation = u64::MAX;
    rig.draft.kv.produced.as_mut().unwrap().generation = u64::MAX;
}

fn inject_nonfinite_residual(rig: &mut CoupledRefusal) {
    let mut invalid = vec![0.0; 10240];
    invalid[10239] = f32::NAN;
    rig.seed.residual = Some(Rc::new(invalid.into_boxed_slice()));
    rig.draft.residual = rig.seed.residual.clone();
}

fn inject_fault(fault: u32, rig: &mut CoupledRefusal) {
    match fault {
        0..=5 => inject_field_fault(fault, rig),
        6 => inject_unrelated_kv(rig),
        7 => inject_generation_overflow(rig),
        8 => rig.seed.epoch = Rc::new(Cell::new(0)),
        9 => rig.expected.origin = QwenSession::test_session(rig.frame.binding.clone()).target_origin().unwrap(),
        10 => inject_nonfinite_residual(rig),
        _ => unreachable!(),
    }
}

fn assert_refused_without_mutation(fault: u32, rig: &mut CoupledRefusal) {
    let cells = Rc::clone(&rig.draft.kv.cells);
    let residual = Rc::clone(rig.draft.residual.as_ref().unwrap());
    let generation = rig.draft.epoch.get();
    let original_generation = rig.original.generation;
    let result = rig.draft.restore_first_seed_checked(&rig.expected, &rig.seed, &mut rig.original);
    let expected_error = match fault {
        7 => Error::Overflow,
        10 => Error::NonFinite,
        _ => Error::IdentityMismatch,
    };
    assert_eq!(result, Err(expected_error));
    assert_eq!(rig.draft.epoch.get(), generation);
    assert_eq!(rig.original.generation, original_generation);
    assert_eq!(rig.draft.next_position, 1);
    assert!(Rc::ptr_eq(&rig.draft.kv.cells, &cells));
    assert!(Rc::ptr_eq(rig.draft.residual.as_ref().unwrap(), &residual));
}

#[test]
fn first_seed_coupled_refusal_never_remints_or_mutates() {
    for fault in 0..11 {
        let mut rig = arrange_coupled_refusal();
        inject_fault(fault, &mut rig);
        assert_refused_without_mutation(fault, &mut rig);
        rig.seed.retained = rig.real_retained;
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
    for _ in 0..5 {
        retained.push(draft.checkpoint_first_seed(actual).unwrap());
    }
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
    draft.commit(&frame, first.clone(), vec![0.0; 10240].into_boxed_slice()).unwrap();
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
    assert_eq!(next.ring_validate(&next_frame), Err(Error::IdentityMismatch));
    next_frame.generation = 1;
    assert_eq!(next.ring_validate(&next_frame), Err(Error::IdentityMismatch));
}
#[test]
fn ring_restore_requires_reload_for_old_numerical_mirror() {
    let (mut draft, frame) = draft();
    let first = pending(&draft, &frame);
    draft.commit(&frame, first.clone(), vec![0.0; 10240].into_boxed_slice()).unwrap();
    let checkpoint = draft.checkpoint().unwrap();
    let mut next_frame = frame.clone();
    next_frame.position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap();
    let second = pending(&draft, &next_frame);
    draft.commit(&next_frame, second, vec![0.0; 10240].into_boxed_slice()).unwrap();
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
    assert_eq!(draft.commit(&wrong, stale.clone(), vec![0.0; 10240].into_boxed_slice()), Err(Error::IdentityMismatch));
    assert_eq!(draft.next_position, 0);
    let initial = draft.checkpoint().unwrap();
    draft.restore(&initial).unwrap();
    wrong.generation = 1;
    assert_eq!(draft.commit(&wrong, stale, vec![0.0; 10240].into_boxed_slice()), Err(Error::IdentityMismatch));
    let fresh = pending(&draft, &wrong);
    let mut invalid = vec![0.0; 10240];
    invalid[10239] = f32::NAN;
    assert_eq!(draft.commit(&wrong, fresh.clone(), invalid.into_boxed_slice()), Err(Error::NonFinite));
    assert_eq!(draft.next_position, 0);
    assert!(draft.residual.is_none());
    draft.commit(&wrong, fresh, vec![0.0; 10240].into_boxed_slice()).unwrap();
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
