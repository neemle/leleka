//! Pins the verified-window publication: a refused one leaves the session untouched, rounds advance the lineage while
//! the recurrent state lags until the end-of-phase publication closes it, and priors of another owner or layer are
//! refused.

use super::{Error, GdnPrior, OriginalVerifiedLineage, PlePrior, QwenSession, STATE_CAPACITY, predecessors_after};
use crate::model_binding::weight_binding::BindingIdentity;

fn session(gdn: &[usize], ple: bool) -> QwenSession<'static> {
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    session.layer_count = 48;
    session.ple_required = ple;
    for &slot in gdn {
        session.gdn_layers[slot] = true;
    }
    session
}
fn gdn_after(prior: &GdnPrior, rows: usize) -> GdnPrior {
    GdnPrior::from_original_verified(
        prior,
        rows,
        vec![0.5; 128 * 48 * 128].into_boxed_slice(),
        vec![0.25; 10240 * 3].into_boxed_slice(),
    )
    .unwrap()
}
/// The priors the verifier would yield after `rows` more committed rows from the base's state position.
fn state_after(session: &QwenSession<'static>, rows: usize) -> OriginalVerifiedLineage<'static> {
    let base = session.original_verified_base().unwrap();
    let mut lineage = OriginalVerifiedLineage::empty();
    for slot in 0..STATE_CAPACITY {
        lineage.gdn[slot] = base.gdn[slot].as_ref().map(|prior| gdn_after(prior, rows));
    }
    lineage.ple = base
        .ple
        .as_ref()
        .map(|prior| PlePrior::from_original_verified(prior, rows, vec![0.125; 9 * 10240].into_boxed_slice()).unwrap());
    lineage
}

#[test]
fn predecessors_follow_the_last_two_committed_tokens() {
    assert_eq!(predecessors_after([-1, -1], &[7]), [-1, 7]);
    assert_eq!(predecessors_after([3, 4], &[7]), [4, 7]);
    assert_eq!(predecessors_after([3, 4], &[7, 8]), [7, 8]);
    assert_eq!(predecessors_after([3, 4], &[7, 8, 9, 10]), [9, 10]);
    assert_eq!(predecessors_after([3, 4], &[]), [3, 4]);
}

#[test]
fn base_at_position_zero_is_the_zero_priors_and_publication_advances_exactly_the_accepted_rows() {
    let mut session = session(&[0, 1, 2], true);
    let base = session.original_verified_base().unwrap();
    assert_eq!((base.position, base.state_position), (0, 0));
    assert!(base.ple.is_some() && base.qsa.iter().all(Option::is_none));
    assert_eq!(base.gdn.iter().filter(|p| p.is_some()).count(), 3);
    let lineage = state_after(&session, 3);
    let origin = session.publish_original_verified(&[11, 12, 13], 1000, lineage).unwrap();
    assert_eq!(origin.next_position(), 3);
    assert_eq!(session.next_position, 3);
    assert_eq!(session.predecessors, [12, 13]);
    origin.validate(&session).unwrap();
    // the next round starts from the published priors, not from zero
    let base = session.original_verified_base().unwrap();
    assert_eq!((base.position, base.state_position), (3, 3));
    assert_eq!(base.gdn[1].as_ref().unwrap().next_position(), 3);
    let lineage = state_after(&session, 1);
    let origin = session.publish_original_verified(&[14], 1000, lineage).unwrap();
    assert_eq!((origin.next_position(), session.predecessors), (4, [13, 14]));
}

fn assert_wrong_counts_refused(session: &mut QwenSession<'static>) {
    // wrong row count for the priors: the priors end at 2, the accepted prefix at 3
    let lineage = state_after(session, 2);
    assert_eq!(session.publish_original_verified(&[1, 2, 3], 1000, lineage).err(), Some(Error::IdentityMismatch));
    // beyond the context bound
    let lineage = state_after(session, 2);
    assert_eq!(session.publish_original_verified(&[1, 2], 1, lineage).err(), Some(Error::InvalidPosition));
}

fn assert_missing_priors_refused(session: &mut QwenSession<'static>) {
    // a missing GDN prior
    let mut lineage = state_after(session, 1);
    lineage.gdn[1] = None;
    assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
    // a missing PLE prior while PLE is required, and a spurious one while it is not
    let mut lineage = state_after(session, 1);
    lineage.ple = None;
    assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
}

fn assert_spurious_ple_refused() {
    let mut plain = session(&[0], false);
    let mut lineage = state_after(&plain, 1);
    lineage.ple = Some(PlePrior::zero(plain.binding.clone(), &plain.ple_owner).unwrap());
    assert_eq!(plain.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
}

fn assert_bad_token_and_window_shapes_refused(session: &mut QwenSession<'static>) {
    // out-of-range token / window shape
    let lineage = state_after(session, 1);
    assert_eq!(session.publish_original_verified(&[248_320], 1000, lineage).err(), Some(Error::InvalidToken));
    assert_eq!(
        session.publish_original_verified(&[], 1000, OriginalVerifiedLineage::empty()).err(),
        Some(Error::IdentityMismatch)
    );
    assert_eq!(
        session.publish_original_verified(&[1; 9], 1000, OriginalVerifiedLineage::empty()).err(),
        Some(Error::IdentityMismatch)
    );
}

#[test]
fn a_refused_publication_leaves_the_session_untouched() {
    let mut session = session(&[0, 1], true);
    assert_wrong_counts_refused(&mut session);
    assert_missing_priors_refused(&mut session);
    assert_spurious_ple_refused();
    assert_bad_token_and_window_shapes_refused(&mut session);
    assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
    assert!(session.ple_state.is_none() && session.gdn_states.iter().all(Option::is_none));
}

#[test]
fn priors_of_another_owner_or_layer_are_refused() {
    let mut session = session(&[0, 1], false);
    let mut other = self::session(&[0, 1], false);
    // a prior derived from another session's owner
    let foreign = state_after(&other, 1);
    assert_eq!(session.publish_original_verified(&[1], 1000, foreign).err(), Some(Error::IdentityMismatch));
    // a prior for the wrong layer in a slot
    let mut lineage = state_after(&session, 1);
    let swapped = lineage.gdn[0].take();
    lineage.gdn[1] = swapped;
    assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
    assert_eq!(session.next_position, 0);
    // the other session is unaffected and still publishes
    let ok = state_after(&other, 1);
    other.publish_original_verified(&[5], 1000, ok).unwrap();
    assert_eq!(other.next_position, 1);
}

fn assert_end_of_phase_publication_closes_the_lag(session: &mut QwenSession<'static>) {
    // priors at the wrong position are refused; the exact position closes the lag
    let wrong = state_after(session, 5);
    assert_eq!(session.publish_original_resident_state(wrong.gdn, wrong.ple).err(), Some(Error::IdentityMismatch));
    assert_eq!(session.original_state_lag(), Some(0));
    let right = state_after(session, 6);
    session.publish_original_resident_state(right.gdn, right.ple).unwrap();
    assert_eq!(session.original_state_lag(), None);
    let base = session.original_verified_base().unwrap();
    assert_eq!((base.position, base.state_position), (6, 6));
    assert_eq!(base.gdn[0].as_ref().unwrap().next_position(), 6);
}

#[test]
fn rounds_advance_the_lineage_while_the_recurrent_state_lags_and_the_end_of_phase_publication_closes_it() {
    let mut session = session(&[0, 1], true);
    assert_eq!(session.original_state_lag(), None);
    // three committed rounds (no QSA layers in this fixture), 2 + 1 + 3 rows
    session.publish_original_verified_rows(&[10, 11], 1000, std::array::from_fn(|_| None)).unwrap();
    assert_eq!((session.next_position, session.original_state_lag()), (2, Some(0)));
    session.publish_original_verified_rows(&[12], 1000, std::array::from_fn(|_| None)).unwrap();
    let origin = session.publish_original_verified_rows(&[13, 14, 15], 1000, std::array::from_fn(|_| None)).unwrap();
    assert_eq!((origin.next_position(), session.predecessors), (6, [14, 15]));
    assert_eq!(session.original_state_lag(), Some(0), "the lag anchor is where the priors stand, not the last round");
    // the host priors still stand at 0 and the base says so
    let base = session.original_verified_base().unwrap();
    assert_eq!((base.position, base.state_position), (6, 0));
    assert_end_of_phase_publication_closes_the_lag(&mut session);
    // nothing to close any more
    let again = state_after(&session, 1);
    assert_eq!(session.publish_original_resident_state(again.gdn, again.ple).err(), Some(Error::IdentityMismatch));
    // the all-at-once path continues from the closed state
    let next = state_after(&session, 1);
    session.publish_original_verified(&[20], 1000, next).unwrap();
    assert_eq!(session.next_position, 7);
}

#[test]
fn the_all_at_once_publication_refuses_an_open_lag_and_round_publication_enforces_the_same_bounds() {
    let mut session = session(&[0], false);
    session.publish_original_verified_rows(&[1], 100, std::array::from_fn(|_| None)).unwrap();
    let lineage = state_after(&session, 2);
    assert_eq!(session.publish_original_verified(&[2], 100, lineage).err(), Some(Error::IdentityMismatch));
    assert_eq!(
        session.publish_original_verified_rows(&[2; 9], 100, std::array::from_fn(|_| None)).err(),
        Some(Error::IdentityMismatch)
    );
    assert_eq!(
        session.publish_original_verified_rows(&[2, 3], 2, std::array::from_fn(|_| None)).err(),
        Some(Error::InvalidPosition)
    );
    assert_eq!(
        session.publish_original_verified_rows(&[-1], 100, std::array::from_fn(|_| None)).err(),
        Some(Error::InvalidToken)
    );
    assert_eq!((session.next_position, session.predecessors), (1, [-1, 1]));
}

#[test]
fn origin_after_names_the_future_position_without_advancing() {
    let session = session(&[0], false);
    let after = session.original_origin_after(4).unwrap();
    assert_eq!(after.next_position(), 4);
    assert!(after.validate(&session).is_err(), "a future origin is not valid until the session advanced");
    assert!(after.validate_projection_branch(&session).is_ok());
    assert_eq!(session.next_position, 0);
}
