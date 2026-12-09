//! Pins the greedy accept rule (stops at the first rejection or EOS), the 512 MiB refusal of the verification journal
//! charge and that the PLE journal admits only the current layer-one GDN attention phase.

use super::{
    Dimension, Error, GdnChunkAnchor, GdnChunkStart, HOST_LIMIT, LayerId, PlePrior, Position, PrefixState, PromptInit,
    QwenChunkTxn, QwenSession, Rc, Row, Stage, TokenId, TokenLayer, VerificationJournal, greedy_prefix,
    host_charge_bounded, verification_extra_charge,
};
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
    let flash = leleka_cuda_driver::FLASH_NEXT.geometry.dims();
    let extra = |rows, end, cells| verification_extra_charge(flash, rows, end, cells);
    assert_eq!(extra(0, 1, 262_144), Err(Error::InvalidDimension));
    assert_eq!(extra(5, 5, 262_144), Err(Error::InvalidDimension));
    assert_eq!(extra(2, 262145, 262_144), Err(Error::InvalidDimension));
    let bounded = |rows, end| host_charge_bounded(flash, rows, end, (256, 262_144));
    for rows in [2, 3] {
        let charge = bounded(rows, rows as u64).unwrap() + extra(rows, rows as u64, 262_144).unwrap();
        assert!(charge < HOST_LIMIT);
    }
    let four = bounded(4, 4).unwrap() + extra(4, 4, 262_144).unwrap();
    assert!(four > HOST_LIMIT);
    assert!(extra(3, 190000, 262_144).unwrap() > extra(3, 3, 262_144).unwrap());
    // One rolling state of Flash-Next per extra row, plus the retained pointer vectors and the journal's own states.
    let state = std::mem::size_of::<PrefixState>();
    assert_eq!(extra(2, 2, 262_144), Ok(118_038_912 + 2 * state));
}

// This tests private session/phase admission, NOT a ModelBinding, CUDA
// numerical producer, completed model row, or a joint-commit certificate.
fn ple_gdn_fixture<'a>(session: &'a mut QwenSession<'static>) -> QwenChunkTxn<'a, 'static> {
    session.layer_count = 48;
    session.ple_required = true;
    session.gdn_layers[1] = true;
    let binding = session.binding.clone();
    let origin = session.target_origin().unwrap();
    let position = Position::new(0, crate::qwen_forward::contract::trained_dimension()).unwrap();
    let input = crate::qwen_forward::input::InputReady::test_fixture(token(3), position, binding);
    let row = Row { token: token(3), position, predecessors: [-1, -1], input: Some(Rc::new(input)), completed: 1 };
    let init = PromptInit { origin, rows: vec![row], witnesses: Vec::new() };
    let mut txn = QwenChunkTxn::fresh(session, init, (None, 1, true));
    txn.verification = Some(single_state_journal());
    txn.next_ple = None;
    txn.next_gdn = std::array::from_fn(|_| None);
    txn.next_qsa = std::array::from_fn(|_| None);
    txn.next_layer = 1;
    txn
}

fn single_state_journal() -> VerificationJournal {
    let state = PrefixState {
        ple: None,
        gdn: std::array::from_fn(|_| None),
        device_gdn: std::array::from_fn(|_| None),
        qsa: std::array::from_fn(|_| None),
        head: None,
    };
    VerificationJournal { states: vec![state], device_lease: None }
}
type Txn<'a> = QwenChunkTxn<'a, 'static>;

fn layer_of(index: u64) -> LayerId {
    LayerId::new(index, Dimension::new(48).unwrap()).unwrap()
}

fn row_position() -> Position {
    Position::new(0, crate::qwen_forward::contract::trained_dimension()).unwrap()
}

/// Stages the next PLE prior of `layer` as the transaction's own and returns it.
fn stage_next_ple(txn: &mut Txn<'_>, layer: LayerId, position: Position) -> PlePrior {
    use crate::qwen_forward::input::PlePending;
    let prior = PlePrior::zero(txn.session.binding.clone(), &txn.session.ple_owner).unwrap();
    let pending = PlePending::test_next(&prior, &TokenLayer::new(token(3), position, layer)).unwrap();
    pending.validate(&prior, TokenLayer::new(token(3), position, layer)).unwrap();
    let next = pending.into_prior();
    txn.next_ple = Some(next.clone());
    next
}

fn assert_ple_recorded_without_gdn_prior(txn: &mut Txn<'_>, layer: LayerId, position: Position, next: &PlePrior) {
    // Original blanket guard still refuses host GDN prior publication.
    assert_eq!(txn.verification_row_position(0, position), Err(Error::IdentityMismatch));
    assert_eq!(txn.record_verification_prior(0, layer, position), Err(Error::IdentityMismatch));
    assert_eq!(txn.record_verification_ple(0, position), Ok(()));
    assert!(txn.verification.as_ref().unwrap().states[0].ple.as_ref().unwrap().same_state(next));
    assert!(txn.verification.as_ref().unwrap().states[0].gdn[1].is_none());
    assert_eq!(txn.gdn_chunk.as_ref().unwrap().accepted, 0);
}

/// Replaces the chunk's GDN anchor by a copy with one field changed (`refusal` 1: layer, 2: end, 3: count).
fn replace_anchor(txn: &mut Txn<'_>, start: &GdnChunkStart, refusal: u32) {
    let anchor = &start.0;
    txn.gdn_chunk.as_mut().unwrap().start = GdnChunkStart(Rc::new(GdnChunkAnchor {
        binding: anchor.binding.clone(),
        chunk: anchor.chunk.clone(),
        prior: anchor.prior.clone(),
        layer: if refusal == 1 { layer_of(0) } else { anchor.layer },
        first: anchor.first,
        end: if refusal == 2 { 2 } else { anchor.end },
        count: if refusal == 3 { 2 } else { anchor.count },
    }));
}

/// Refusals 0 to 7 break the chunk, anchor and phase cursors.
fn break_phase_state(txn: &mut Txn<'_>, refusal: u32, start: &GdnChunkStart) {
    match refusal {
        0 => txn.chunk = Rc::new(()),
        1 | 2 | 3 => replace_anchor(txn, start, refusal),
        4 => txn.attention.layer = None,
        5 => txn.attention.next = 1,
        6 => txn.rows[0].completed = 0,
        7 => txn.next_row = 1,
        _ => unreachable!(),
    }
}

/// Refusals 8 to 15 break the journal, the PLE owner, the session or the phase authority.
fn break_authority(txn: &mut Txn<'_>, refusal: u32, layer: LayerId, position: Position) {
    use crate::qwen_forward::input::{PleOwner, PlePending};
    match refusal {
        8 => txn.gdn_chunk.as_mut().unwrap().accepted = 1,
        9 => txn.rows[0].position = Position::new(1, crate::qwen_forward::contract::trained_dimension()).unwrap(),
        10 => {
            let foreign = PlePrior::zero(txn.session.binding.clone(), &PleOwner::new()).unwrap();
            txn.next_ple = Some(
                PlePending::test_next(&foreign, &TokenLayer::new(token(3), position, layer)).unwrap().into_prior(),
            );
        }
        11 => txn.aborted = true,
        12 => txn.session.reset().unwrap(),
        13 => txn.micro.active = None,
        14 => txn.batch.layer = Some(layer),
        15 => txn.attention.authorized = Some(0),
        _ => unreachable!(),
    }
}

fn refuse_with(refusal: u32) {
    use crate::model_binding::weight_binding::BindingIdentity;
    let (layer, position) = (layer_of(1), row_position());
    let mut session = QwenSession::test_session(BindingIdentity::test_identity());
    let mut txn = ple_gdn_fixture(&mut session);
    // Production constructors mint this actual session's anchor/window.
    let start = txn.begin_gdn_chunk(layer).unwrap();
    let window = txn.open_micro_window(layer).unwrap();
    txn.attention.layer = Some(layer);
    let next = stage_next_ple(&mut txn, layer, position);
    assert_ple_recorded_without_gdn_prior(&mut txn, layer, position, &next);
    // Restore the empty private PLE journal slot before each refusal.
    txn.verification.as_mut().unwrap().states[0].ple = None;
    if refusal < 8 {
        break_phase_state(&mut txn, refusal, &start);
    } else {
        break_authority(&mut txn, refusal, layer, position);
    }
    let error = txn.record_verification_ple(0, position).unwrap_err();
    assert!(matches!(error, Error::IdentityMismatch | Error::Unsupported(Stage::Session)));
    assert!(txn.verification.as_ref().unwrap().states[0].ple.is_none());
    assert!(txn.verification.as_ref().unwrap().states[0].gdn[1].is_none());
    drop(window);
}

#[test]
fn ple_journal_admits_only_current_layer_one_gdn_attention_phase() {
    use crate::model_binding::weight_binding::BindingIdentity;
    use crate::qwen_forward::input::PlePending;
    let (layer, position) = (layer_of(1), row_position());
    for refusal in 0..16 {
        refuse_with(refusal);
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
