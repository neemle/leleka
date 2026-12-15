//! Rolling GDN, PLE and QSA priors of a prompt transaction and their staging, and the abort: both physical restores
//! are attempted and the accepted target branch is read back from the session, never inferred.

use super::{
    DenseWeightCache, DraftRollback, Error, GdnPrior, GrRole, InputReady, LayerId, ModelBinding, OriginalPromptTxn,
    OriginalSessionCheckpoint, PlePrior, Position, PromptWeights, Rc, ResidentQsaLayer, ResidentQsaOwners,
    ResidentQsaPrior, ResidentQsaSeal, Result, STATE_CAPACITY, draft,
};

impl<'session, 'driver> OriginalPromptTxn<'session, 'driver> {
    /// The rolling GDN state at the window start: the session's prior, or the zero state at position 0.
    fn gdn_start_prior(&self, slot: usize, layer: LayerId) -> Result<GdnPrior> {
        let prior = match &self.session.gdn_states[slot] {
            Some(prior) => prior.clone(),
            None if self.phase.first == 0 => {
                GdnPrior::zero(self.session.binding.clone(), &self.session.gdn_owner, layer)?
            }
            None => return Err(Error::IdentityMismatch),
        };
        prior.validate(
            &self.session.binding,
            &self.session.gdn_owner,
            layer,
            Position::new(self.phase.first, self.session.binding.position_dimension())?,
        )?;
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn gdn_prior(&self, layer: LayerId) -> Result<GdnPrior> {
        self.validate_phase(GrRole::Attention(layer.get()), true)?;
        let slot = layer.get() as usize;
        let known = slot < self.session.layer_count as usize;
        if !known || !self.session.gdn_layers[slot] || self.gdn_completed.get() & (1 << slot) != 0 {
            return Err(Error::IdentityMismatch);
        }
        if let Some(prior) = self.gdn_priors.borrow()[slot].as_ref() {
            return Ok(prior.clone());
        }
        let prior = self.gdn_start_prior(slot, layer)?;
        self.gdn_priors.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?[slot] = Some(prior.clone());
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn stage_gdn(&self, prior: &GdnPrior, next: GdnPrior) -> Result<()> {
        let layer = prior.layer();
        let actual = self.gdn_prior(layer)?;
        if !actual.same_state(prior) {
            return Err(Error::IdentityMismatch);
        }
        next.validate(
            &self.session.binding,
            &self.session.gdn_owner,
            layer,
            Position::new(self.phase.end, self.session.binding.position_dimension())?,
        )?;
        self.next_gdn.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?[layer.get() as usize] = Some(next);
        self.gdn_completed.set(self.gdn_completed.get() | (1 << layer.get()));
        Ok(())
    }
    /// The PLE prior stands at position `at` of the session.
    fn validate_ple_at(&self, prior: &PlePrior, at: u64) -> Result<()> {
        prior.validate(
            &self.session.binding,
            &self.session.ple_owner,
            Position::new(at, self.session.binding.position_dimension())?,
        )
    }
    /// The rolling PLE state at the window start: the session's prior, or the zero state at position 0.
    fn ple_start_prior(&self) -> Result<PlePrior> {
        let prior = match &self.session.ple_state {
            Some(prior) => prior.clone(),
            None if self.phase.first == 0 => PlePrior::zero(self.session.binding.clone(), &self.session.ple_owner)?,
            None => return Err(Error::IdentityMismatch),
        };
        self.validate_ple_at(&prior, self.phase.first)?;
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn ple_prior(&self) -> Result<PlePrior> {
        self.validate_phase(GrRole::Attention(1), false)?;
        if !self.session.ple_required || self.next_ple.borrow().is_some() {
            return Err(Error::IdentityMismatch);
        }
        if let Some(prior) = self.ple_prior.borrow().as_ref() {
            return Ok(prior.clone());
        }
        let prior = self.ple_start_prior()?;
        *self.ple_prior.try_borrow_mut().map_err(|_| Error::IdentityMismatch)? = Some(prior.clone());
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn stage_ple(&self, prior: &PlePrior, next: PlePrior) -> Result<()> {
        self.check()?;
        if !self.phase.ple_done.get() || self.next_ple.borrow().is_some() {
            return Err(Error::IdentityMismatch);
        }
        let actual = self.ple_prior.borrow().clone().ok_or(Error::IdentityMismatch)?;
        // Initial zero prior must be retained by the authentic producer; its
        // owner/range validation is authoritative even when no prior is stored.
        self.validate_ple_at(prior, self.phase.first)?;
        if !actual.same_state(prior) {
            return Err(Error::IdentityMismatch);
        }
        self.validate_ple_at(&next, self.phase.end)?;
        *self.next_ple.try_borrow_mut().map_err(|_| Error::IdentityMismatch)? = Some(next);
        Ok(())
    }
    pub(in crate::qwen_forward) fn qsa_prior(
        &self,
        binding: &ModelBinding,
        layer: LayerId,
    ) -> Result<ResidentQsaPrior<'driver>> {
        self.validate_phase(GrRole::Attention(layer.get()), true)?;
        let slot = layer.get() as usize;
        let known = slot < self.session.layer_count as usize;
        if !known || !self.session.qsa_layers[slot] || self.qsa_completed.get() & (1 << slot) != 0 {
            return Err(Error::IdentityMismatch);
        }
        let prior = self.session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?.clone();
        prior.validate_for_session(binding, self.session, layer, self.phase.first)?;
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn input_references(&self) -> Result<Vec<&InputReady>> {
        self.check()?;
        if self.inputs.len() != self.tokens.len() {
            return Err(Error::IdentityMismatch);
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(self.inputs.len()).map_err(|_| Error::InputAllocation)?;
        rows.extend(self.inputs.iter().map(Rc::as_ref));
        Ok(rows)
    }
    pub(in crate::qwen_forward) fn abort(
        self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        checkpoint: &OriginalSessionCheckpoint<'driver>,
    ) -> Result<()> {
        self.phase.failed.set(true);
        self.session.restore_original_checkpoint(binding, dense, layers, checkpoint)
    }
    /// Rebind the restored draft to the target branch read back from the session; the failure, if any.
    fn rebind_draft(
        &self,
        draft: &mut draft::OriginalDraftSession<'driver>,
        prior: &draft::OriginalDraftCheckpoint,
    ) -> Option<Error> {
        match self.session.target_origin() {
            Ok(actual) => draft.rebind_restored(prior, &actual).err(),
            Err(error) => Some(error),
        }
    }
    /// Attempt both physical restores even if one fails. The accepted target
    /// branch is read back only after the real layer rollback; it is never
    /// inferred from a requested position or the draft's end metadata.
    pub(in crate::qwen_forward) fn abort_with_draft(
        self,
        weights: PromptWeights<'_, 'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        checkpoint: &OriginalSessionCheckpoint<'driver>,
        rollback: DraftRollback<'_, 'driver>,
    ) -> Result<()> {
        let PromptWeights { binding, dense } = weights;
        let DraftRollback { draft, prior } = rollback;
        self.phase.failed.set(true);
        let mut first = draft.restore_physical(binding, dense, prior).err();
        let draft_error = first;
        let mut target_failed = false;
        if let Err(error) = self.session.restore_original_checkpoint(binding, dense, layers, checkpoint) {
            target_failed = true;
            first.get_or_insert(error);
        }
        if first.is_none() {
            first = self.rebind_draft(draft, prior);
        }
        match first {
            Some(error) => self.settle_draft_failure(draft, (target_failed, draft_error.as_ref()), error),
            None => Ok(()),
        }
    }
    /// A draft that only refused (nothing touched) while the target came back is not a lost owner: the request fails,
    /// the ring waits for the reset to the empty prompt, the executor stays usable (STRA-414). Any other failure marks
    /// the draft failed and is reported.
    fn settle_draft_failure(
        self,
        draft: &mut draft::OriginalDraftSession<'driver>,
        (target_failed, draft_error): (bool, Option<&Error>),
        error: Error,
    ) -> Result<()> {
        if draft.settle_refusal(target_failed, draft_error) {
            return Ok(());
        }
        draft.mark_failed();
        self.session.note_mtp_failure(&error);
        Err(error)
    }
    pub(in crate::qwen_forward) fn stage_qsa(
        &self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        seal: ResidentQsaSeal<'driver>,
    ) -> Result<()> {
        let layer = seal.layer();
        let prior = self.qsa_prior(binding, layer)?;
        let owners = ResidentQsaOwners { binding, cache: dense, session: self.session };
        seal.validate_for(owners, layer, self.phase.first, self.len())?;
        if !seal.previous_matches(&prior) {
            return Err(Error::IdentityMismatch);
        }
        seal.next_prior().validate_for_session(binding, self.session, layer, self.phase.end)?;
        self.next_qsa.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?[layer.get() as usize] = Some(seal);
        self.qsa_completed.set(self.qsa_completed.get() | (1 << layer.get()));
        Ok(())
    }
}
