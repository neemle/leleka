//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
use crate::model_binding::qwen4exp_input::BindingIdentity;
use crate::qwen_forward::contract::Dimension;

#[test]
fn retained_gr_handoff_identity_is_lazy_and_refuses_same_position_rebegin() {
    // Actual contextless begin/abort state; no fabricated device producer.
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    let session_owner = Rc::clone(&session.owner);
    let first_owner = {
        let first = session.begin(token(1), position(0)).unwrap();
        assert!(first.residual_handoff.get().is_none());
        let owner = first.residual_handoff_owner().unwrap();
        assert!(Rc::ptr_eq(&owner, &first.residual_handoff_owner().unwrap()));
        owner
    };
    assert!(Rc::ptr_eq(&session_owner, &session.owner));
    let second = session.begin(token(1), position(0)).unwrap();
    assert!(second.residual_handoff.get().is_none());
    assert!(!Rc::ptr_eq(
        &first_owner,
        &second.residual_handoff_owner().unwrap()
    ));
}

fn token(value: u64) -> TokenId {
    TokenId::new(value, Dimension::new(248_320).unwrap()).unwrap()
}

fn position(value: u64) -> Position {
    Position::new(value, crate::qwen_forward::contract::position_dimension()).unwrap()
}

#[test]
fn headfree_prefill_refuses_metadata_completion_without_actual_final_producer() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 48;
    let result = session.transact_completion(token(3), position(0), &binding, |txn| {
        txn.stage_input(InputReady::test_fixture(
            token(3),
            position(0),
            binding.clone(),
        ))?;
        // Synthetic count is only a refusal fixture; it cannot certify prefill.
        txn.completed_layers = 48;
        Ok(None)
    });
    assert_eq!(result, Err(Error::Unsupported(Stage::Executor)));
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
}

#[test]
fn headfree_prefill_refuses_zero_layer_fixture_and_preserves_history() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    let result = session.transact_completion(token(3), position(0), &binding, |txn| {
        txn.stage_input(InputReady::test_fixture(
            token(3),
            position(0),
            binding.clone(),
        ))?;
        Ok(None)
    });
    assert_eq!(result, Err(Error::Unsupported(Stage::Executor)));
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
}

#[test]
fn qsa_session_prior_is_private_and_required_state_cannot_be_skipped() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 4;
    session.qsa_layers[3] = true;
    let layer = LayerId::new(3, Dimension::new(4).unwrap()).unwrap();
    {
        let mut txn = session.begin(token(3), position(0)).unwrap();
        let prior = txn.qsa_prior(layer).unwrap();
        assert!(txn.qsa_prior(layer).unwrap().same_state(&prior));
        let foreign = QsaIndexPrior::empty(binding.clone(), &QsaOwner::new(), layer).unwrap();
        assert_eq!(
            txn.validate_qsa_prior(&foreign, layer),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(txn.validate_qsa_prior(&prior, layer), Ok(()));
        let gdn_layer = LayerId::new(0, Dimension::new(4).unwrap()).unwrap();
        assert!(matches!(txn.qsa_prior(gdn_layer), Err(Error::InvalidLayer)));
    }
    assert!(session.qsa_states[3].is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(
        session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            // Completion markers isolate the state gate, not model math.
            txn.completed_layers = 4;
            txn.forward_output = Some(token(4));
            Ok(token(4))
        }),
        Err(Error::Unsupported(Stage::QsaIndex))
    );
    assert!(session.qsa_states[3].is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
}

#[test]
fn qsa_session_reset_invalidates_old_generation_even_at_position_zero() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 4;
    session.qsa_layers[3] = true;
    let layer = LayerId::new(3, Dimension::new(4).unwrap()).unwrap();
    let prior = session
        .begin(token(3), position(0))
        .unwrap()
        .qsa_prior(layer)
        .unwrap();
    session.reset().unwrap();
    let mut txn = session.begin(token(3), position(0)).unwrap();
    let fresh = txn.qsa_prior(layer).unwrap();
    assert!(!fresh.same_state(&prior));
    assert_eq!(
        txn.validate_qsa_prior(&prior, layer),
        Err(Error::IdentityMismatch)
    );
    assert_eq!(txn.validate_qsa_prior(&fresh, layer), Ok(()));
}

#[test]
fn ple_session_candidate_is_not_published_on_late_failure_or_missing_history() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 2;
    session.ple_required = true;
    let layer = LayerId::new(1, Dimension::new(2).unwrap()).unwrap();
    let identity = TokenLayer::new(token(3), position(0), layer);
    let result = session.transact(token(3), position(0), &binding, |txn| {
        txn.stage_input(InputReady::test_fixture(
            token(3),
            position(0),
            binding.clone(),
        ))?;
        let prior = txn.ple_prior()?;
        let foreign = PlePrior::zero(binding.clone(), &PleOwner::new())?;
        assert_eq!(
            txn.validate_ple_prior(&foreign),
            Err(Error::IdentityMismatch)
        );
        let pending = PlePending::test_next(&prior, &identity)?;
        txn.stage_ple(&prior, pending)?;
        assert_eq!(
            txn.stage_ple(&prior, PlePending::test_next(&prior, &identity)?),
            Err(Error::IdentityMismatch)
        );
        Err(Error::NonFinite)
    });
    assert_eq!(result, Err(Error::NonFinite));
    assert!(session.ple_state.is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(
        session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            // Isolate the required PLE publication gate from full-model math.
            txn.completed_layers = 2;
            txn.forward_output = Some(token(4));
            Ok(token(4))
        }),
        Err(Error::Unsupported(Stage::Input))
    );
    assert!(session.ple_state.is_none());
    assert_eq!(session.next_position, 0);
}

#[test]
fn ple_session_commit_and_reset_preserve_exact_owner_and_prior_identity() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 2;
    session.ple_required = true;
    let layer = LayerId::new(1, Dimension::new(2).unwrap()).unwrap();
    session
        .transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            let prior = txn.ple_prior()?;
            txn.stage_ple(
                &prior,
                PlePending::test_next(&prior, &TokenLayer::new(token(3), position(0), layer))?,
            )?;
            // Synthetic markers test state publication, not actual model logits.
            txn.completed_layers = 2;
            txn.forward_output = Some(token(4));
            Ok(token(4))
        })
        .unwrap();
    let committed = session.ple_state.as_ref().unwrap().clone();
    assert_eq!((session.next_position, committed.next_position()), (1, 1));
    {
        let mut txn = session.begin(token(4), position(1)).unwrap();
        assert!(txn.ple_prior().unwrap().same_state(&committed));
    }
    assert_eq!(
        session.reset_after_completion(Err(Error::CudaExecution)),
        Err(Error::CudaExecution)
    );
    assert!(session.ple_state.as_ref().unwrap().same_state(&committed));
    assert_eq!(
        committed.validate(&binding, &session.ple_owner, position(1)),
        Ok(())
    );
    session.reset().unwrap();
    assert!(session.ple_state.is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(
        committed.validate(&binding, &session.ple_owner, position(1)),
        Err(Error::IdentityMismatch)
    );
}

#[test]
fn gdn_session_late_failure_discards_candidates_and_required_state_cannot_be_skipped() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 48;
    session.gdn_layers[0] = true;
    let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
    let identity = TokenLayer::new(token(3), position(0), layer);
    let result = session.transact(token(3), position(0), &binding, |txn| {
        txn.stage_input(InputReady::test_fixture(
            token(3),
            position(0),
            binding.clone(),
        ))?;
        let prior = txn.gdn_prior(layer)?;
        let foreign = GdnPrior::zero(binding.clone(), &GdnOwner::new(), layer)?;
        assert_eq!(
            txn.validate_gdn_prior(&foreign, layer),
            Err(Error::IdentityMismatch)
        );
        let pending = GdnPending::test_next(&prior, &identity)?;
        txn.stage_gdn(&prior, pending)?;
        let duplicate = GdnPending::test_next(&prior, &identity)?;
        assert_eq!(
            txn.stage_gdn(&prior, duplicate),
            Err(Error::IdentityMismatch)
        );
        Err(Error::NonFinite)
    });
    assert_eq!(result, Err(Error::NonFinite));
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert!(session.gdn_states[0].is_none());
    assert_eq!(
        session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(
                token(3),
                position(0),
                binding.clone(),
            ))?;
            Ok(token(4))
        }),
        Err(Error::Unsupported(Stage::Gdn))
    );
    assert_eq!(session.next_position, 0);
    assert!(session.gdn_states[0].is_none());
}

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
