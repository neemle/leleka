//! Tests of tests by topic (moved out of the test file by STRA-338):
//! retained_gr_handoff_identity_is_lazy_and_refuses_same_position_rebegin,
//! headfree_prefill_refuses_metadata_completion_without_actual_final_producer,
//! headfree_prefill_refuses_zero_layer_fixture_and_preserves_history,
//! qsa_session_prior_is_private_and_required_state_cannot_be_skipped ....

use super::{
    BindingIdentity, Dimension, Error, GdnOwner, GdnPending, GdnPrior, InputReady, LayerId, PleOwner, PlePending,
    PlePrior, QsaIndexPrior, QsaOwner, QwenSession, Rc, Stage, TokenLayer, position, token,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    BoundLayerKind, Context, FiniteLogits, GrRole, InjectedResidual, ModelBinding, Position, QsaPending, Result,
    TargetStepOrigin, ThreadId, TokenId,
};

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
    assert!(!Rc::ptr_eq(&first_owner, &second.residual_handoff_owner().unwrap()));
}

#[test]
fn headfree_prefill_refuses_metadata_completion_without_actual_final_producer() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 48;
    let result = session.transact_completion(token(3), position(0), &binding, |txn| {
        txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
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
        txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
        Ok(None)
    });
    assert_eq!(result, Err(Error::Unsupported(Stage::Executor)));
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
}

fn assert_qsa_prior_is_private(session: &mut QwenSession, binding: &BindingIdentity, layer: LayerId) {
    let mut txn = session.begin(token(3), position(0)).unwrap();
    let prior = txn.qsa_prior(layer).unwrap();
    assert!(txn.qsa_prior(layer).unwrap().same_state(&prior));
    let foreign = QsaIndexPrior::empty(binding.clone(), &QsaOwner::new(), layer).unwrap();
    assert_eq!(txn.validate_qsa_prior(&foreign, layer), Err(Error::IdentityMismatch));
    assert_eq!(txn.validate_qsa_prior(&prior, layer), Ok(()));
    let gdn_layer = LayerId::new(0, Dimension::new(4).unwrap()).unwrap();
    assert!(matches!(txn.qsa_prior(gdn_layer), Err(Error::InvalidLayer)));
}

#[test]
fn qsa_session_prior_is_private_and_required_state_cannot_be_skipped() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 4;
    session.qsa_layers[3] = true;
    let layer = LayerId::new(3, Dimension::new(4).unwrap()).unwrap();
    assert_qsa_prior_is_private(&mut session, &binding, layer);
    assert!(session.qsa_states[3].is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(
        session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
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
    let prior = session.begin(token(3), position(0)).unwrap().qsa_prior(layer).unwrap();
    session.reset().unwrap();
    let mut txn = session.begin(token(3), position(0)).unwrap();
    let fresh = txn.qsa_prior(layer).unwrap();
    assert!(!fresh.same_state(&prior));
    assert_eq!(txn.validate_qsa_prior(&prior, layer), Err(Error::IdentityMismatch));
    assert_eq!(txn.validate_qsa_prior(&fresh, layer), Ok(()));
}

fn fail_late_with_staged_ple(session: &mut QwenSession, binding: &BindingIdentity, layer: LayerId) {
    let identity = TokenLayer::new(token(3), position(0), layer);
    let result = session.transact(token(3), position(0), binding, |txn| {
        txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
        let prior = txn.ple_prior()?;
        let foreign = PlePrior::zero(binding.clone(), &PleOwner::new())?;
        assert_eq!(txn.validate_ple_prior(&foreign), Err(Error::IdentityMismatch));
        let pending = PlePending::test_next(&prior, &identity)?;
        txn.stage_ple(&prior, pending)?;
        assert_eq!(txn.stage_ple(&prior, PlePending::test_next(&prior, &identity)?), Err(Error::IdentityMismatch));
        Err(Error::NonFinite)
    });
    assert_eq!(result, Err(Error::NonFinite));
}

#[test]
fn ple_session_candidate_is_not_published_on_late_failure_or_missing_history() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 2;
    session.ple_required = true;
    let layer = LayerId::new(1, Dimension::new(2).unwrap()).unwrap();
    fail_late_with_staged_ple(&mut session, &binding, layer);
    assert!(session.ple_state.is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(
        session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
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

fn commit_one_ple_token(session: &mut QwenSession, binding: &BindingIdentity, layer: LayerId) {
    session
        .transact(token(3), position(0), binding, |txn| {
            txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
            let prior = txn.ple_prior()?;
            txn.stage_ple(&prior, PlePending::test_next(&prior, &TokenLayer::new(token(3), position(0), layer))?)?;
            // Synthetic markers test state publication, not actual model logits.
            txn.completed_layers = 2;
            txn.forward_output = Some(token(4));
            Ok(token(4))
        })
        .unwrap();
}

#[test]
fn ple_session_commit_and_reset_preserve_exact_owner_and_prior_identity() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 2;
    session.ple_required = true;
    let layer = LayerId::new(1, Dimension::new(2).unwrap()).unwrap();
    commit_one_ple_token(&mut session, &binding, layer);
    let committed = session.ple_state.as_ref().unwrap().clone();
    assert_eq!((session.next_position, committed.next_position()), (1, 1));
    {
        let mut txn = session.begin(token(4), position(1)).unwrap();
        assert!(txn.ple_prior().unwrap().same_state(&committed));
    }
    assert_eq!(session.reset_after_completion(Err(Error::CudaExecution)), Err(Error::CudaExecution));
    assert!(session.ple_state.as_ref().unwrap().same_state(&committed));
    assert_eq!(committed.validate(&binding, &session.ple_owner, position(1)), Ok(()));
    session.reset().unwrap();
    assert!(session.ple_state.is_none());
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert_eq!(committed.validate(&binding, &session.ple_owner, position(1)), Err(Error::IdentityMismatch));
}

fn fail_late_with_staged_gdn(session: &mut QwenSession, binding: &BindingIdentity, layer: LayerId) {
    let identity = TokenLayer::new(token(3), position(0), layer);
    let result = session.transact(token(3), position(0), binding, |txn| {
        txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
        let prior = txn.gdn_prior(layer)?;
        let foreign = GdnPrior::zero(binding.clone(), &GdnOwner::new(), layer)?;
        assert_eq!(txn.validate_gdn_prior(&foreign, layer), Err(Error::IdentityMismatch));
        let pending = GdnPending::test_next(&prior, &identity)?;
        txn.stage_gdn(&prior, pending)?;
        let duplicate = GdnPending::test_next(&prior, &identity)?;
        assert_eq!(txn.stage_gdn(&prior, duplicate), Err(Error::IdentityMismatch));
        Err(Error::NonFinite)
    });
    assert_eq!(result, Err(Error::NonFinite));
}

#[test]
fn gdn_session_late_failure_discards_candidates_and_required_state_cannot_be_skipped() {
    let binding = BindingIdentity::test_identity();
    let mut session = QwenSession::test_session(binding.clone());
    session.layer_count = 48;
    session.gdn_layers[0] = true;
    let layer = LayerId::new(0, Dimension::new(48).unwrap()).unwrap();
    fail_late_with_staged_gdn(&mut session, &binding, layer);
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert!(session.gdn_states[0].is_none());
    assert_eq!(
        session.transact(token(3), position(0), &binding, |txn| {
            txn.stage_input(InputReady::test_fixture(token(3), position(0), binding.clone()))?;
            Ok(token(4))
        }),
        Err(Error::Unsupported(Stage::Gdn))
    );
    assert_eq!(session.next_position, 0);
    assert!(session.gdn_states[0].is_none());
}
