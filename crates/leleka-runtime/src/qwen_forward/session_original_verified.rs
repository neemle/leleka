//! Publication of a verified Original window into the target session.
//!
//! The native verifier journals a window and its commit graph replays exactly the accepted rows into the
//! verifier-owned canonical GDN state, the PLE history and the twelve resident QSA index/K-V owners. Nothing
//! reaches the session until that commit event completed. This module is the session half of that
//! hand-over, in two granularities that share one rule: every prior is validated against the exact position
//! it claims BEFORE the first canonical field is assigned, exactly like `OriginalPromptTxn::publish`, so a
//! refusal leaves the session untouched. It mints no numerical result and fabricates no prior: each
//! GDN/PLE/QSA prior must come from the matching committed owner.
//!
//! * `publish_original_verified_rows` is the per-round step: position, predecessors and the twelve
//!   resident QSA witnesses (cheap checkpoints of the verifier's own journal). The recurrent GDN/PLE host
//!   priors are NOT touched; they stay at the position they were last published at (`state_lag`).
//! * `publish_original_resident_state` closes that lag once, at the end of a decode phase, from the
//!   verifier's canonical image (one device-to-host transfer per request instead of one per round).
//! * `publish_original_verified` does both at once for a caller that has everything in hand.
//!
//! While the lag is open the session refuses prompt transactions and checkpoints (their priors would
//! describe a position the session does not hold); a checkpoint restore replaces every prior and ends it.
use super::*;
use super::checkpoint::{committed_origin,origin_at};
use super::super::qsa_index::prompt_device::resident_device::ResidentQsaPrior;

/// Largest verified window (`kVerifyMaxT`).
pub(in crate::qwen_forward) const MAX_WINDOW_ROWS: usize = 8;

/// The priors a verified window continues from. GDN and PLE stand at `state_position` (the session's
/// position unless the lag is open); the resident QSA witnesses stand at `position`.
pub(in crate::qwen_forward) struct OriginalVerifiedBase<'driver> {
    pub(in crate::qwen_forward) position: u64,
    pub(in crate::qwen_forward) state_position: u64,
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
        let state_position = self.state_lag.unwrap_or(self.next_position);
        let ple = if self.ple_required {
            Some(match &self.ple_state {
                Some(prior) => prior.clone(),
                None if state_position == 0 => PlePrior::zero(self.binding.clone(), &self.ple_owner)?,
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
                    None if state_position == 0 => {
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
        Ok(OriginalVerifiedBase { position: self.next_position, state_position, ple, gdn, qsa })
    }

    /// The twelve resident QSA witnesses at the session's position (the per-round publication replaces
    /// exactly these). Cheap: no recurrent prior is materialized.
    pub(in crate::qwen_forward) fn original_qsa_witnesses(&self) -> Result<[Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY]> {
        self.target_origin()?;
        if self.layer_count != 48 {
            return Err(Error::IdentityMismatch);
        }
        let mut qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for slot in 0..STATE_CAPACITY {
            if self.qsa_layers[slot] {
                qsa[slot] = Some(self.resident_qsa_states[slot].clone().ok_or(Error::IdentityMismatch)?);
            } else if self.resident_qsa_states[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(qsa)
    }

    /// After a verifier phase the resident layers were rolled back to this session's witnesses and now hold
    /// fresh witness objects of the same lineage (`ResidentQsaLayer::restore` mints one per layer). The
    /// session adopts exactly those objects: each must name the session's own position and the right layer,
    /// and every one is validated before the first is assigned.
    pub(in crate::qwen_forward) fn adopt_original_qsa_witnesses(
        &mut self,
        restored: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
    ) -> Result<()> {
        self.target_origin()?;
        if self.layer_count != 48 {
            return Err(Error::IdentityMismatch);
        }
        self.check_qsa(&restored, self.next_position)?;
        self.complete_cuda()?;
        self.qsa_states = std::array::from_fn(|_| None);
        self.resident_qsa_states = restored;
        Ok(())
    }

    /// The two committed tokens before the next input, oldest first (-1 = absent): the hash context of the
    /// next window's first PLE row.
    pub(in crate::qwen_forward) fn original_predecessors(&self) -> Result<[i32; 2]> {
        self.target_origin()?;
        Ok(self.predecessors)
    }
    /// Whether the model's first layers take a PLE input.
    pub(in crate::qwen_forward) fn original_ple_required(&self) -> bool {
        self.ple_required
    }
    /// The position the recurrent GDN/PLE priors stand at while they lag, `None` when in step.
    pub(in crate::qwen_forward) fn original_state_lag(&self) -> Option<u64> {
        self.state_lag
    }

    /// The origin the target will have once `rows` more positions are committed on this branch.
    pub(in crate::qwen_forward) fn original_origin_after(&self, rows: usize) -> Result<TargetStepOrigin> {
        self.target_origin()?;
        let end = self.next_position.checked_add(rows as u64).ok_or(Error::Overflow)?;
        Ok(origin_at(self, end))
    }

    fn check_accepted(&self, accepted: &[i32], limit: u64, max_rows: usize) -> Result<(u64, Position)> {
        self.target_origin()?;
        if self.layer_count != 48 || accepted.is_empty() || accepted.len() > max_rows {
            return Err(Error::IdentityMismatch);
        }
        if accepted.iter().any(|&token| !(0..248_320).contains(&token)) {
            return Err(Error::InvalidToken);
        }
        let end = self.next_position.checked_add(accepted.len() as u64).ok_or(Error::Overflow)?;
        if end > limit {
            return Err(Error::InvalidPosition);
        }
        Ok((end, Position::new(end, super::super::contract::position_dimension())?))
    }
    fn check_qsa(&self, qsa: &[Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY], end: u64) -> Result<()> {
        for slot in 0..STATE_CAPACITY {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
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
        Ok(())
    }
    fn check_state(&self, gdn: &[Option<GdnPrior>; STATE_CAPACITY], ple: &Option<PlePrior>, at: Position) -> Result<()> {
        if self.ple_required {
            ple.as_ref().ok_or(Error::IdentityMismatch)?.validate(&self.binding, &self.ple_owner, at)?;
        } else if ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        for slot in 0..STATE_CAPACITY {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
            match (self.gdn_layers[slot], &gdn[slot]) {
                (true, Some(prior)) => prior.validate(&self.binding, &self.gdn_owner, layer, at)?,
                (false, None) => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(())
    }

    /// Per-round publication: advance position and predecessors by the accepted INPUT tokens and replace
    /// the twelve resident QSA witnesses. The GDN/PLE host priors are left where they are and the lag opens
    /// (or stays open) at the position they stand at. `limit` is the last position a state may end at.
    pub(in crate::qwen_forward) fn publish_original_verified_rows(
        &mut self,
        accepted: &[i32],
        limit: u64,
        qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
    ) -> Result<TargetStepOrigin> {
        self.complete_cuda()?;
        self.publish_original_verified_rows_fenced(accepted, limit, qsa)
    }

    /// `publish_original_verified_rows` for a caller that has already fenced every producer of what it publishes
    /// (the verifier's commit event, then the drained batch of witness checkpoints): no context-wide synchronize,
    /// which would also wait for the work the Original runs beside the commit (adaptive expert swaps, the draft).
    pub(in crate::qwen_forward) fn publish_original_verified_rows_fenced(
        &mut self,
        accepted: &[i32],
        limit: u64,
        qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
    ) -> Result<TargetStepOrigin> {
        if self.cuda_failed {
            return Err(Error::CudaExecution);
        }
        let (end, _) = self.check_accepted(accepted, limit, MAX_WINDOW_ROWS)?;
        self.check_qsa(&qsa, end)?;
        // No fallible operation after the first canonical assignment.
        let predecessors = predecessors_after(self.predecessors, accepted);
        let lag = self.state_lag.unwrap_or(self.next_position);
        self.state_lag = Some(lag);
        self.qsa_states = std::array::from_fn(|_| None);
        self.resident_qsa_states = qsa;
        self.predecessors = predecessors;
        self.next_position = end;
        Ok(committed_origin(self))
    }

    /// End-of-phase publication: the recurrent GDN and PLE priors, read back from the verifier's canonical
    /// image, at the session's CURRENT position. Closes the lag.
    pub(in crate::qwen_forward) fn publish_original_resident_state(
        &mut self,
        gdn: [Option<GdnPrior>; STATE_CAPACITY],
        ple: Option<PlePrior>,
    ) -> Result<()> {
        self.target_origin()?;
        if self.layer_count != 48 || self.state_lag.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let at = Position::new(self.next_position, super::super::contract::position_dimension())?;
        self.check_state(&gdn, &ple, at)?;
        self.complete_cuda()?;
        self.ple_state = ple;
        self.gdn_states = gdn;
        self.state_lag = None;
        Ok(())
    }

    /// Both granularities at once, for a caller that holds every next prior: the session must be in step.
    pub(in crate::qwen_forward) fn publish_original_verified(
        &mut self,
        accepted: &[i32],
        limit: u64,
        lineage: OriginalVerifiedLineage<'driver>,
    ) -> Result<TargetStepOrigin> {
        let (end, end_position) = self.check_accepted(accepted, limit, MAX_WINDOW_ROWS)?;
        if self.state_lag.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let OriginalVerifiedLineage { ple, gdn, qsa } = lineage;
        self.check_state(&gdn, &ple, end_position)?;
        self.check_qsa(&qsa, end)?;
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

    #[test]
    fn a_refused_publication_leaves_the_session_untouched() {
        let mut session = session(&[0, 1], true);
        // wrong row count for the priors: the priors end at 2, the accepted prefix at 3
        let lineage = state_after(&session, 2);
        assert_eq!(session.publish_original_verified(&[1, 2, 3], 1000, lineage).err(), Some(Error::IdentityMismatch));
        // beyond the context bound
        let lineage = state_after(&session, 2);
        assert_eq!(session.publish_original_verified(&[1, 2], 1, lineage).err(), Some(Error::InvalidPosition));
        // a missing GDN prior
        let mut lineage = state_after(&session, 1);
        lineage.gdn[1] = None;
        assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        // a missing PLE prior while PLE is required, and a spurious one while it is not
        let mut lineage = state_after(&session, 1);
        lineage.ple = None;
        assert_eq!(session.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        let mut plain = self::session(&[0], false);
        let mut lineage = state_after(&plain, 1);
        lineage.ple = Some(PlePrior::zero(plain.binding.clone(), &plain.ple_owner).unwrap());
        assert_eq!(plain.publish_original_verified(&[1], 1000, lineage).err(), Some(Error::IdentityMismatch));
        // out-of-range token / window shape
        let lineage = state_after(&session, 1);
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
        // priors at the wrong position are refused; the exact position closes the lag
        let wrong = state_after(&session, 5);
        assert_eq!(session.publish_original_resident_state(wrong.gdn, wrong.ple).err(), Some(Error::IdentityMismatch));
        assert_eq!(session.original_state_lag(), Some(0));
        let right = state_after(&session, 6);
        session.publish_original_resident_state(right.gdn, right.ple).unwrap();
        assert_eq!(session.original_state_lag(), None);
        let base = session.original_verified_base().unwrap();
        assert_eq!((base.position, base.state_position), (6, 6));
        assert_eq!(base.gdn[0].as_ref().unwrap().next_position(), 6);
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
}
