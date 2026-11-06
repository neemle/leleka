//! Tests of tests by topic (moved out of the test file by STRA-338): gdn_session_commit_advances_all_state_once_and_failed_reset_preserves_owner, full_forward_guard_refuses_skipped_layers_missing_logits_and_wrong_callback_token, context_seam_missing_owner_refuses_after_identity_checks, context_seam_wrong_thread_refuses_before_backend_access ....

#[allow(unused_imports)]
use super::*;


#[test]
fn gdn_session_commit_advances_all_state_once_and_failed_reset_preserves_owner() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 48;
    session.gdn_layers[0] = true;
    let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
    session
        .transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            let prior = txn.gdn_prior(layer)?;
            let pending =
                GdnPending::test_next(&prior, &TokenLayer::new(token(3), position(0), layer))?;
            txn.stage_gdn(&prior, pending)?;
            // Synthetic completion markers isolate recurrent publication;
            // this test does not execute layers or produce model logits.
            txn.completed_layers = 48;
            txn.forward_output = Some(token(4));
            Ok(token(4))
        })
        .unwrap();
    let committed = session.gdn_states[0].as_ref().unwrap().clone();
    assert_eq!((session.next_position, committed.next_position()), (1, 1));
    assert_eq!(
        session.reset_after_completion(Err(Error::CudaExecution)),
        Err(Error::CudaExecution)
    );
    assert!(
        session.gdn_states[0]
            .as_ref()
            .unwrap()
            .same_state(&committed)
    );
    assert_eq!(
        committed.validate(&binding, &session.gdn_owner, layer, position(1)),
        Ok(())
    );
    session.reset().unwrap();
    assert!(session.gdn_states[0].is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(
        committed.validate(&binding, &session.gdn_owner, layer, position(1)),
        Err(Error::IdentityMismatch)
    );
}

#[test]
fn full_forward_guard_refuses_skipped_layers_missing_logits_and_wrong_callback_token() {
    let binding = BindingIdentity::test_identity();
    for (completed, proved_output, expected) in [
        (0, Some(token(4)), Error::Unsupported(Stage::Executor)),
        (1, None, Error::Unsupported(Stage::Executor)),
        (1, Some(token(5)), Error::IdentityMismatch),
    ] {
        let mut session = QwenSession::test_session(binding.clone());
        session.layer_count = 1;
        assert_eq!(
            session.transact(token(3), position(0), &binding, |txn| {
                txn.stage_input(InputReady::test_fixture(
                    token(3),
                    position(0),
                    binding.clone(),
                ))?;
                txn.completed_layers = completed;
                txn.forward_output = proved_output;
                Ok(token(4))
            }),
            Err(expected)
        );
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    }
    let mut session = QwenSession::test_session(binding);
    session.layer_count = 2;
    let mut txn = session.begin(token(3), position(0)).unwrap();
    let bound = Dimension::new(2).unwrap();
    let identity =
        |layer| TokenLayer::new(token(3), position(0), LayerId::new(layer, bound).unwrap());
    assert_eq!(
        txn.validate_layer_completion(identity(1)),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(txn.validate_layer_completion(identity(0)), Ok(()));
    txn.completed_layers = 1;
    assert_eq!(
        txn.validate_layer_completion(identity(0)),
        Err(Error::IdentityMismatch)
    );
    txn.forward_output = Some(token(4));
    assert_eq!(
        txn.validate_layer_completion(identity(1)),
        Err(Error::IdentityMismatch)
    );
}

#[test]
fn context_seam_missing_owner_refuses_after_identity_checks() {
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    let mut txn = session.begin(token(1), position(0)).unwrap();
    assert_eq!(
        txn.cuda_context().err(),
        Some(Error::Unsupported(Stage::Session))
    );
    txn.binding = BindingIdentity::test_identity();
    assert_eq!(txn.cuda_context().err(), Some(Error::IdentityMismatch));
}

#[test]
fn context_seam_wrong_thread_refuses_before_backend_access() {
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    let mut txn = session.begin(token(1), position(0)).unwrap();
    txn.owner_thread = std::thread::spawn(|| std::thread::current().id())
        .join()
        .unwrap();
    assert_eq!(txn.cuda_context().err(), Some(Error::IdentityMismatch));
}

#[test]
fn context_seam_failed_reset_keeps_committed_snapshot() {
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    session.predecessors = [17, 21];
    session.next_position = 2;
    session.cuda_failed = true;
    let owner = Rc::clone(&session.owner);
    assert_eq!(
        session.reset_after_completion(Err(Error::CudaExecution)),
        Err(Error::CudaExecution)
    );
    assert_eq!(session.predecessors, [17, 21]);
    assert_eq!(session.next_position, 2);
    assert!(Rc::ptr_eq(&owner, &session.owner));
    assert!(session.cuda_failed);
    session.reset_after_completion(Ok(())).unwrap();
    assert_eq!(session.predecessors, [-1, -1]);
    assert_eq!(session.next_position, 0);
    assert!(!Rc::ptr_eq(&owner, &session.owner));
    assert!(!session.cuda_failed);
}

#[test]
fn context_seam_cuda_failure_blocks_new_steps_without_committing() {
    let identity = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(identity.clone());
    assert_eq!(
        session.transact(token(1), position(0), &identity, |_| Err(
            Error::CudaExecution
        )),
        Err(Error::CudaExecution)
    );
    assert_eq!(session.predecessors, [-1, -1]);
    assert_eq!(session.next_position, 0);
    assert_eq!(
        session.begin(token(1), position(0)).err(),
        Some(Error::CudaExecution)
    );
    // Contextless fixtures exercise only the local state guard. A real
    // device-backed reset additionally requires Context::synchronize.
    session.reset().unwrap();
    assert!(session.begin(token(1), position(0)).is_ok());
}

#[test]
fn committed_predecessors_advance_oldest_first_and_reset() {
    let identity = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(identity.clone());

    let output = session
        .transact(token(17), position(0), &identity, |txn| {
            assert_eq!(txn.input_predecessors()?, [-1, -1]);
            txn.stage_input(InputReady::test_fixture(
                token(17),
                position(0),
                identity.clone(),
            ))?;
            Ok(token(18))
        })
        .unwrap();
    assert_eq!(output, token(18));

    session
        .transact(token(21), position(1), &identity, |txn| {
            assert_eq!(txn.input_predecessors()?, [-1, 17]);
            txn.stage_input(InputReady::test_fixture(
                token(21),
                position(1),
                identity.clone(),
            ))?;
            Ok(token(22))
        })
        .unwrap();

    let third = session.begin(token(22), position(2)).unwrap();
    assert_eq!(third.input_predecessors().unwrap(), [17, 21]);
    drop(third);

    session.reset().unwrap();
    let fresh = session.begin(token(9), position(0)).unwrap();
    assert_eq!(fresh.input_predecessors().unwrap(), [-1, -1]);
}

#[test]
fn failed_or_dropped_transaction_does_not_advance_committed_state() {
    let identity = BindingIdentity::test_identity();
    let other = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(identity.clone());

    assert_eq!(
        session.transact(token(3), position(0), &other, |_| Ok(token(8))),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(
        session.transact(token(3), position(0), &identity, |txn| {
            assert_eq!(txn.input_predecessors()?, [-1, -1]);
            txn.stage_input(InputReady::test_fixture(token(3), position(0), other))?;
            Ok(token(4))
        }),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(
        session.transact(token(3), position(0), &identity, |_txn| {
            Err(Error::Unsupported(Stage::Input))
        }),
        Err(Error::Unsupported(Stage::Input))
    );

    let current = session.begin(token(4), position(0)).unwrap();
    assert_eq!(current.token(), token(4));
    assert_eq!(current.input_predecessors().unwrap(), [-1, -1]);
}

#[test]
fn begin_rejects_skips_and_repeats_before_mutation() {
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    assert_eq!(
        session.begin(token(1), position(1)).err(),
        Some(Error::InvalidPosition)
    );
    let binding = session.binding.clone();
    session
        .transact(token(1), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(1),
                position(0),
                binding.clone(),
            ))?;
            Ok(token(2))
        })
        .unwrap();
    assert_eq!(
        session.begin(token(1), position(0)).err(),
        Some(Error::InvalidPosition)
    );
    assert_eq!(
        session.begin(token(2), position(1)).unwrap().token(),
        token(2)
    );
}
