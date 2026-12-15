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
use super::super::qsa_index::prompt_device::resident_device::ResidentQsaPrior;
use super::checkpoint::{committed_origin, origin_at};
use super::{Error, GdnPrior, LayerId, PlePrior, Position, QwenSession, Result, STATE_CAPACITY, TargetStepOrigin};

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
    /// The PLE prior at `state_position`: the retained one, or the zero prior at position 0; none without PLE.
    fn verified_ple(&self, state_position: u64) -> Result<Option<PlePrior>> {
        if !self.ple_required {
            return Ok(None);
        }
        Ok(Some(match &self.ple_state {
            Some(prior) => prior.clone(),
            None if state_position == 0 => PlePrior::zero(self.binding.clone(), &self.ple_owner)?,
            None => return Err(Error::IdentityMismatch),
        }))
    }
    /// The GDN prior of `slot` at `state_position`: the retained one, or the zero prior at position 0.
    fn verified_gdn(&self, slot: usize, state_position: u64) -> Result<GdnPrior> {
        Ok(match &self.gdn_states[slot] {
            Some(prior) => prior.clone(),
            None if state_position == 0 => {
                let layer = LayerId::new(slot as u64, self.binding.layer_dimension())?;
                GdnPrior::zero(self.binding.clone(), &self.gdn_owner, layer)?
            }
            None => return Err(Error::IdentityMismatch),
        })
    }
    /// The current priors, for deriving the lineage after the next accepted prefix. Position 0 has no
    /// published GDN/PLE state yet; the zero priors are the genuine initial ones, as in the prompt transaction.
    pub(in crate::qwen_forward) fn original_verified_base(&self) -> Result<OriginalVerifiedBase<'driver>> {
        self.target_origin()?;
        if self.layer_count != self.binding.layers() {
            return Err(Error::IdentityMismatch);
        }
        let state_position = self.state_lag.unwrap_or(self.next_position);
        let ple = self.verified_ple(state_position)?;
        let mut gdn: [Option<GdnPrior>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        let mut qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for slot in 0..STATE_CAPACITY {
            if self.gdn_layers[slot] {
                gdn[slot] = Some(self.verified_gdn(slot, state_position)?);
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
    pub(in crate::qwen_forward) fn original_qsa_witnesses(
        &self,
    ) -> Result<[Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY]> {
        self.target_origin()?;
        if self.layer_count != self.binding.layers() {
            return Err(Error::IdentityMismatch);
        }
        let mut qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for ((target, &is_qsa), state) in qsa.iter_mut().zip(&self.qsa_layers).zip(&self.resident_qsa_states) {
            if is_qsa {
                *target = Some(state.clone().ok_or(Error::IdentityMismatch)?);
            } else if state.is_some() {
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
        if self.layer_count != self.binding.layers() {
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
        if self.layer_count != self.binding.layers() || accepted.is_empty() || accepted.len() > max_rows {
            return Err(Error::IdentityMismatch);
        }
        if accepted.iter().any(|&token| !(0..248_320).contains(&token)) {
            return Err(Error::InvalidToken);
        }
        let end = self.next_position.checked_add(accepted.len() as u64).ok_or(Error::Overflow)?;
        if end > limit {
            return Err(Error::InvalidPosition);
        }
        Ok((end, Position::new(end, self.binding.position_dimension())?))
    }
    fn check_qsa(&self, qsa: &[Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY], end: u64) -> Result<()> {
        let covered = (self.binding.layers() as usize).min(STATE_CAPACITY);
        for (slot, (&is_qsa, prior)) in self.qsa_layers.iter().zip(qsa).enumerate().take(covered) {
            let layer = LayerId::new(slot as u64, self.binding.layer_dimension())?;
            match (is_qsa, prior) {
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
    /// A PLE model holds a PLE prior valid at `at`; other models hold none.
    fn check_state_ple(&self, ple: &Option<PlePrior>, at: Position) -> Result<()> {
        if self.ple_required {
            ple.as_ref().ok_or(Error::IdentityMismatch)?.validate(&self.binding, &self.ple_owner, at)?;
        } else if ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn check_state(
        &self,
        gdn: &[Option<GdnPrior>; STATE_CAPACITY],
        ple: &Option<PlePrior>,
        at: Position,
    ) -> Result<()> {
        self.check_state_ple(ple, at)?;
        let covered = (self.binding.layers() as usize).min(STATE_CAPACITY);
        for (slot, (&is_gdn, prior)) in self.gdn_layers.iter().zip(gdn).enumerate().take(covered) {
            let layer = LayerId::new(slot as u64, self.binding.layer_dimension())?;
            match (is_gdn, prior) {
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
        if self.layer_count != self.binding.layers() || self.state_lag.is_none() {
            return Err(Error::IdentityMismatch);
        }
        let at = Position::new(self.next_position, self.binding.position_dimension())?;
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
mod tests;
