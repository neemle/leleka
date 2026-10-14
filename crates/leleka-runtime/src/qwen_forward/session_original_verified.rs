//! Publication of a verified Original window into the target session.
//!
//! The native verifier journals a window and its commit graph replays exactly the accepted rows into the
//! verifier-owned canonical GDN state, the PLE history and the twelve resident QSA index/K-V owners. Nothing
//! reaches the session until that commit event completed. This module is the session half of that
//! hand-over: the caller reads the committed state back, derives the next priors from the CURRENT ones
//! (`original_verified_base`), and this module validates every one of them before a single canonical field is
//! assigned, exactly like `OriginalPromptTxn::publish`. It mints no numerical result and fabricates no prior:
//! each GDN/PLE/QSA prior must come from the matching committed owner and must sit at the exact position the
//! accepted prefix ends.
use super::*;
use super::checkpoint::{committed_origin,origin_at};
use super::super::qsa_index::prompt_device::resident_device::ResidentQsaPrior;

/// Largest verified window (`kVerifyMaxT`).
pub(in crate::qwen_forward) const MAX_ACCEPTED_ROWS: usize = 8;

/// The priors a verified window continues from: the session's CURRENT lineage, zero-seeded only at
/// position 0 (the same rule the prompt transaction applies).
pub(in crate::qwen_forward) struct OriginalVerifiedBase<'driver> {
    pub(in crate::qwen_forward) position: u64,
    pub(in crate::qwen_forward) ple: Option<PlePrior>,
    pub(in crate::qwen_forward) gdn: [Option<GdnPrior>; STATE_CAPACITY],
    pub(in crate::qwen_forward) qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
}

/// The next priors after the accepted prefix, one per stateful layer of the model.
pub(in crate::qwen_forward) struct OriginalVerifiedLineage<'driver> {
    pub(in crate::qwen_forward) ple: Option<PlePrior>,
    pub(in crate::qwen_forward) gdn: [Option<GdnPrior>; STATE_CAPACITY],
    pub(in crate::qwen_forward) qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
}
impl<'driver> OriginalVerifiedLineage<'driver> {
    pub(in crate::qwen_forward) fn empty() -> Self {
        Self { ple: None, gdn: std::array::from_fn(|_| None), qsa: std::array::from_fn(|_| None) }
    }
}

/// Last two committed tokens after `accepted` follow `predecessors` (oldest first, -1 = absent).
pub(in crate::qwen_forward) fn predecessors_after(predecessors: [i32; 2], accepted: &[i32]) -> [i32; 2] {
    match accepted {
        [] => predecessors,
        [only] => [predecessors[1], *only],
        [.., a, b] => [*a, *b],
    }
}

impl<'driver> QwenSession<'driver> {
    /// The current priors, for deriving the lineage after the next accepted prefix. Position 0 has no
    /// published GDN/PLE state yet; the zero priors are the genuine initial ones, as in the prompt transaction.
    pub(in crate::qwen_forward) fn original_verified_base(&self) -> Result<OriginalVerifiedBase<'driver>> {
        self.target_origin()?;
        if self.layer_count != 48 {
            return Err(Error::IdentityMismatch);
        }
        let ple = if self.ple_required {
            Some(match &self.ple_state {
                Some(prior) => prior.clone(),
                None if self.next_position == 0 => PlePrior::zero(self.binding.clone(), &self.ple_owner)?,
                None => return Err(Error::IdentityMismatch),
            })
        } else {
            None
        };
        let mut gdn: [Option<GdnPrior>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        let mut qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for slot in 0..STATE_CAPACITY {
            if self.gdn_layers[slot] {
                gdn[slot] = Some(match &self.gdn_states[slot] {
                    Some(prior) => prior.clone(),
                    None if self.next_position == 0 => {
                        GdnPrior::zero(self.binding.clone(), &self.gdn_owner, LayerId::new(slot as u64, Dimension::new(48)?)?)?
                    }
                    None => return Err(Error::IdentityMismatch),
                });
            }
            if self.qsa_layers[slot] {
                qsa[slot] = Some(self.resident_qsa_states[slot].clone().ok_or(Error::IdentityMismatch)?);
            } else if self.resident_qsa_states[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(OriginalVerifiedBase { position: self.next_position, ple, gdn, qsa })
    }

    /// The two committed tokens before the next input, oldest first (-1 = absent): the hash context of the
    /// next window's first PLE row.
    pub(in crate::qwen_forward) fn original_predecessors(&self) -> Result<[i32; 2]> {
        self.target_origin()?;
        Ok(self.predecessors)
    }

    /// The origin the target will have once `rows` more positions are committed on this branch.
    pub(in crate::qwen_forward) fn original_origin_after(&self, rows: usize) -> Result<TargetStepOrigin> {
        self.target_origin()?;
        let end = self.next_position.checked_add(rows as u64).ok_or(Error::Overflow)?;
        Ok(origin_at(self, end))
    }

    /// Publish the accepted prefix of a verified window. `accepted` are the committed INPUT tokens, in order
    /// (the first is the window's row 0 input); `limit` is the context bound (the last position a state may
    /// end at). Every prior is validated against the exact end position before the first assignment, so a
    /// refusal leaves the session untouched. Returns the new committed origin.
    pub(in crate::qwen_forward) fn publish_original_verified(
        &mut self,
        accepted: &[i32],
        limit: u64,
        lineage: OriginalVerifiedLineage<'driver>,
    ) -> Result<TargetStepOrigin> {
        self.target_origin()?;
        if self.layer_count != 48 || !(1..=MAX_ACCEPTED_ROWS).contains(&accepted.len()) {
            return Err(Error::IdentityMismatch);
        }
        if accepted.iter().any(|&token| !(0..248_320).contains(&token)) {
            return Err(Error::InvalidToken);
        }
        let end = self.next_position.checked_add(accepted.len() as u64).ok_or(Error::Overflow)?;
        if end > limit {
            return Err(Error::InvalidPosition);
        }
        let end_position = Position::new(end, super::super::contract::position_dimension())?;
        let OriginalVerifiedLineage { ple, gdn, qsa } = lineage;
        if self.ple_required {
            ple.as_ref()
                .ok_or(Error::IdentityMismatch)?
                .validate(&self.binding, &self.ple_owner, end_position)?;
        } else if ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        for slot in 0..STATE_CAPACITY {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
            match (self.gdn_layers[slot], &gdn[slot]) {
                (true, Some(prior)) => prior.validate(&self.binding, &self.gdn_owner, layer, end_position)?,
                (false, None) => {}
                _ => return Err(Error::IdentityMismatch),
            }
            match (self.qsa_layers[slot], &qsa[slot]) {
                (true, Some(prior)) => {
                    if prior.layer() != layer {
                        return Err(Error::IdentityMismatch);
                    }
                    prior.validate_for_identity(&self.binding, self, layer, end)?;
                }
                (false, None) => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        self.complete_cuda()?;
        // No fallible operation after the first canonical assignment.
        let predecessors = predecessors_after(self.predecessors, accepted);
        self.ple_state = ple;
        self.gdn_states = gdn;
        self.qsa_states = std::array::from_fn(|_| None);
        self.resident_qsa_states = qsa;
        self.predecessors = predecessors;
        self.next_position = end;
        Ok(committed_origin(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_binding::qwen4exp_input::BindingIdentity;

    fn session(gdn: &[usize], ple: bool) -> QwenSession<'static> {
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        session.layer_count = 48;
        session.ple_required = ple;
        for &slot in gdn {
            session.gdn_layers[slot] = true;
        }
        session
    }
    fn layer(slot: usize) -> LayerId {
        LayerId::new(slot as u64, Dimension::new(48).unwrap()).unwrap()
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
    fn lineage_after(session: &QwenSession<'static>, rows: usize) -> OriginalVerifiedLineage<'static> {
        let base = session.original_verified_base().unwrap();
        let mut lineage = OriginalVerifiedLineage::empty();
        for slot in 0..STATE_CAPACITY {
            lineage.gdn[slot] = base.gdn[slot].as_ref().map(|prior| gdn_after(prior, rows));
        }
        lineage.ple = base.ple.as_ref().map(|prior| {
            PlePrior::from_original_verified(prior, rows, vec![0.125; 9 * 10240].into_boxed_slice()).unwrap()
        });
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
        assert_eq!(base.position, 0);
        assert!(base.ple.is_some() && base.qsa.iter().all(Option::is_none));
        assert_eq!(base.gdn.iter().filter(|p| p.is_some()).count(), 3);
        let lineage = lineage_after(&session, 3);
        let origin = session.publish_original_verified(&[11, 12, 13], 1000, lineage).unwrap();
        assert_eq!(origin.next_position(), 3);
        assert_eq!(session.next_position, 3);
        assert_eq!(session.predecessors, [12, 13]);
        origin.validate(&session).unwrap();
        // the next round starts from the published priors, not from zero
        let base = session.original_verified_base().unwrap();
        assert_eq!(base.position, 3);
        assert_eq!(base.gdn[1].as_ref().unwrap().next_position(), 3);
        let lineage = lineage_after(&session, 1);
        let origin = session.publish_original_verified(&[14], 1000, lineage).unwrap();
        assert_eq!((origin.next_position(), session.predecessors), (4, [13, 14]));
    }

    #[test]
    fn a_refused_publication_leaves_the_session_untouched() {
        let mut session = session(&[0, 1], true);
        // wrong row count for the priors: the priors end at 2, the accepted prefix at 3
        let lineage = lineage_after(&session, 2);
        assert_eq!(session.publish_original_verified(&[1, 2, 3], 1000, lineage).err(), Some(Error::IdentityMismatch));
        // beyond the context bound
        let lineage = lineage_after(&session, 2);
        assert_eq!(session.publish_original_verified(&[1, 2], 1, lineage).err(), Some(Error::InvalidPosition));
        // a missing GDN prior
        let mut lineage = lineage_after(&session, 1);
        lineage.gdn[1] = None;
        assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        // a missing PLE prior while PLE is required, and a spurious one while it is not
        let mut lineage = lineage_after(&session, 1);
        lineage.ple = None;
        assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        let mut plain = self::session(&[0], false);
        let mut lineage = lineage_after(&plain, 1);
        lineage.ple = Some(PlePrior::zero(plain.binding.clone(), &plain.ple_owner).unwrap());
        assert_eq!(plain.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        // out-of-range token / window shape
        let lineage = lineage_after(&session, 1);
        assert_eq!(session.publish_original_verified(&[248_320], 1000, lineage).err(), Some(Error::InvalidToken));
        assert_eq!(
            session.publish_original_verified(&[], 1000, OriginalVerifiedLineage::empty()).err(),
            Some(Error::IdentityMismatch)
        );
        assert_eq!(
            session.publish_original_verified(&[1; 9], 1000, OriginalVerifiedLineage::empty()).err(),
            Some(Error::IdentityMismatch)
        );
        assert_eq!((session.next_position, session.predecessors), (0, [-1, -1]));
        assert!(session.ple_state.is_none() && session.gdn_states.iter().all(Option::is_none));
    }

    #[test]
    fn priors_of_another_owner_or_layer_are_refused() {
        let mut session = session(&[0, 1], false);
        let mut other = self::session(&[0, 1], false);
        // a prior derived from another session's owner
        let foreign = lineage_after(&other, 1);
        assert_eq!(session.publish_original_verified(&[1], 1000, foreign).err(), Some(Error::IdentityMismatch));
        // a prior for the wrong layer in a slot
        let mut lineage = lineage_after(&session, 1);
        let swapped = lineage.gdn[0].take();
        lineage.gdn[1] = swapped;
        assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        assert_eq!(session.next_position, 0);
        // the other session is unaffected and still publishes
        let ok = lineage_after(&other, 1);
        other.publish_original_verified(&[5], 1000, ok).unwrap();
        assert_eq!(other.next_position, 1);
        let _ = layer(0);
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
}
