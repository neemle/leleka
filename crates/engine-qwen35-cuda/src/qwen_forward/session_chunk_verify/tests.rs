//! Unit tests of this module (moved out of the file by STRA-338; the test ids are unchanged).

use super::*;
fn token(value: u64) -> TokenId {
    TokenId::new(value, Dimension::new(248320).unwrap()).unwrap()
}
#[test]
fn real_head_decision_stops_at_first_rejection_or_eos() {
    let ids = [token(10), token(11), token(12)];
    let heads = [token(11), token(12), token(13)];
    let eos_token = token(2);
    let eos = Some(eos_token);
    assert_eq!(greedy_prefix(ids[0], None, &ids, &heads), Ok((3, token(13))));
    assert_eq!(
        greedy_prefix(ids[0], None, &[ids[0], ids[1], eos_token], &[ids[1], eos_token, token(13)]),
        Ok((3, token(13)))
    );
    assert_eq!(greedy_prefix(ids[0], eos, &ids, &heads), Ok((3, token(13))));
    assert_eq!(greedy_prefix(ids[0], eos, &[ids[0], token(99), ids[2]], &heads), Ok((1, token(11))));
    assert_eq!(greedy_prefix(ids[0], eos, &[ids[0], ids[1], token(99)], &heads), Ok((2, token(12))));
    assert_eq!(greedy_prefix(ids[0], eos, &ids, &[eos_token, ids[2], token(13)]), Ok((1, eos_token)));
    assert_eq!(greedy_prefix(ids[0], eos, &[token(99)], &heads[..1]), Err(Error::IdentityMismatch));
    assert_eq!(greedy_prefix(eos_token, eos, &ids, &heads), Err(Error::IdentityMismatch));
    assert_eq!(greedy_prefix(ids[0], eos, &ids, &heads[..2]), Err(Error::IdentityMismatch));
}
#[test]
fn complete_journal_charge_preserves_512_mib_refusal() {
    assert_eq!(verification_extra_charge(0, 1), Err(Error::InvalidDimension));
    assert_eq!(verification_extra_charge(5, 5), Err(Error::InvalidDimension));
    assert_eq!(verification_extra_charge(2, 262145), Err(Error::InvalidDimension));
    for rows in [2, 3] {
        let charge = host_charge_bounded(rows, rows as u64, 256).unwrap()
            + verification_extra_charge(rows, rows as u64).unwrap();
        assert!(charge < HOST_LIMIT);
    }
    let four = host_charge_bounded(4, 4, 256).unwrap() + verification_extra_charge(4, 4).unwrap();
    assert!(four > HOST_LIMIT);
    assert!(verification_extra_charge(3, 190000).unwrap() > verification_extra_charge(3, 3).unwrap());
}

// This tests private session/phase admission, NOT a ModelBinding, CUDA
// numerical producer, completed model row, or a joint-commit certificate.
fn ple_gdn_fixture<'a>(session: &'a mut QwenSession<'static>) -> QwenChunkTxn<'a, 'static> {
    session.layer_count = 48;
    session.ple_required = true;
    session.gdn_layers[1] = true;
    let binding = session.binding.clone();
    let origin = session.target_origin().unwrap();
    let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
    let input = crate::qwen_forward::input::InputReady::test_fixture(token(3), position, binding);
    QwenChunkTxn {
        verification: Some(VerificationJournal {
            states: vec![PrefixState {
                ple: None,
                gdn: std::array::from_fn(|_| None),
                device_gdn: std::array::from_fn(|_| None),
                qsa: std::array::from_fn(|_| None),
                head: None,
            }],
            device_lease: None,
        }),
        next_ple: None,
        next_gdn: std::array::from_fn(|_| None),
        gdn_chunk: None,
        next_qsa: std::array::from_fn(|_| None),
        session,
        origin,
        chunk: Rc::new(()),
        rows: vec![Row {
            token: token(3),
            position,
            predecessors: [-1, -1],
            input: Some(Rc::new(input)),
            completed: 1,
        }],
        witnesses: Vec::new(),
        next_layer: 1,
        next_row: 0,
        batch_layer: None,
        batch_rows: Vec::new(),
        batch_completed: 0,
        attention_layer: None,
        attention_next: 0,
        attention_sources: Vec::new(),
        attention_authorized: None,
        known_next: None,
        output: None,
        finished: false,
        aborted: false,
        end: 1,
        windowed: true,
        micro_cursor: 0,
        active_micro: None,
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        test_micro_width: 64,
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        test_window_journal: Vec::new(),
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        test_partial_words: 0,
    }
}
#[test]
fn ple_journal_admits_only_current_layer_one_gdn_attention_phase() {
    use crate::model_binding::qwen4exp_input::BindingIdentity;
    use crate::qwen_forward::input::{PleOwner, PlePending};
    let layer = LayerId::new(1, Dimension::new(48).unwrap()).unwrap();
    let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
    for refusal in 0..16 {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = ple_gdn_fixture(&mut session);
        // Production constructors mint this actual session's anchor/window.
        let start = txn.begin_gdn_chunk(layer).unwrap();
        let window = txn.open_micro_window(layer).unwrap();
        txn.attention_layer = Some(layer);
        let prior = PlePrior::zero(txn.session.binding.clone(), &txn.session.ple_owner).unwrap();
        let pending = PlePending::test_next(&prior, &TokenLayer::new(token(3), position, layer)).unwrap();
        pending.validate(&prior, TokenLayer::new(token(3), position, layer)).unwrap();
        let next = pending.into_prior();
        txn.next_ple = Some(next.clone());
        // Original blanket guard still refuses host GDN prior publication.
        assert_eq!(txn.verification_row_position(0, position), Err(Error::IdentityMismatch));
        assert_eq!(txn.record_verification_prior(0, layer, position), Err(Error::IdentityMismatch));
        assert_eq!(txn.record_verification_ple(0, position), Ok(()));
        assert!(txn.verification.as_ref().unwrap().states[0].ple.as_ref().unwrap().same_state(&next));
        assert!(txn.verification.as_ref().unwrap().states[0].gdn[1].is_none());
        assert_eq!(txn.gdn_chunk.as_ref().unwrap().accepted, 0);
        // Restore the empty private PLE journal slot before each refusal.
        txn.verification.as_mut().unwrap().states[0].ple = None;
        match refusal {
            0 => txn.chunk = Rc::new(()),
            1 | 2 | 3 => {
                let anchor = &start.0;
                txn.gdn_chunk.as_mut().unwrap().start = GdnChunkStart(Rc::new(GdnChunkAnchor {
                    binding: anchor.binding.clone(),
                    chunk: anchor.chunk.clone(),
                    prior: anchor.prior.clone(),
                    layer: if refusal == 1 {
                        LayerId::new(0, Dimension::new(48).unwrap()).unwrap()
                    } else {
                        anchor.layer
                    },
                    first: anchor.first,
                    end: if refusal == 2 { 2 } else { anchor.end },
                    count: if refusal == 3 { 2 } else { anchor.count },
                }));
            }
            4 => txn.attention_layer = None,
            5 => txn.attention_next = 1,
            6 => txn.rows[0].completed = 0,
            7 => txn.next_row = 1,
            8 => txn.gdn_chunk.as_mut().unwrap().accepted = 1,
            9 => txn.rows[0].position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap(),
            10 => {
                let foreign = PlePrior::zero(txn.session.binding.clone(), &PleOwner::new()).unwrap();
                txn.next_ple = Some(
                    PlePending::test_next(&foreign, &TokenLayer::new(token(3), position, layer)).unwrap().into_prior(),
                );
            }
            11 => txn.aborted = true,
            12 => txn.session.reset().unwrap(),
            13 => txn.active_micro = None,
            14 => txn.batch_layer = Some(layer),
            15 => txn.attention_authorized = Some(0),
            _ => unreachable!(),
        }
        let error = txn.record_verification_ple(0, position).unwrap_err();
        assert!(matches!(error, Error::IdentityMismatch | Error::Unsupported(Stage::Session)));
        assert!(txn.verification.as_ref().unwrap().states[0].ple.is_none());
        assert!(txn.verification.as_ref().unwrap().states[0].gdn[1].is_none());
        drop(window);
    }
    // The absent-GDN path preserves its existing position/owner/slot rules.
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    let mut txn = ple_gdn_fixture(&mut session);
    let prior = PlePrior::zero(txn.session.binding.clone(), &txn.session.ple_owner).unwrap();
    txn.next_ple =
        Some(PlePending::test_next(&prior, &TokenLayer::new(token(3), position, layer)).unwrap().into_prior());
    assert_eq!(txn.record_verification_ple(0, position), Ok(()));
    assert_eq!(txn.record_verification_ple(0, position), Err(Error::IdentityMismatch));
}
