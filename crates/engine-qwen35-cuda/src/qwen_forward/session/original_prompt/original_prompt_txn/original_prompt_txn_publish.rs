//! Publication of a prompt transaction into the session: every GDN and QSA slot must stand at the end position with
//! its seal, and permits are prepared first so the state installation is infallible assignment.

use super::super::super::super::qsa_index::prompt_device::resident_device::ResidentQsaPublication;
use super::{
    DenseWeightCache, DevicePhase, Error, GdnPrior, LayerId, ModelBinding, OriginalPromptTxn, PlePrior,
    Position, PromptPublication, PromptWeights, ResidentQsaLayer, ResidentQsaOwners, ResidentQsaPrior, ResidentQsaSeal,
    Result, STATE_CAPACITY, TargetStepOrigin, TokenId, draft,
};

impl<'session, 'driver> OriginalPromptTxn<'session, 'driver> {
    /// The final rows, the sampled token and the draft KV all name this transaction and agree on the next token.
    fn validate_publish_inputs(
        &self,
        binding: &ModelBinding,
        completed: &super::super::super::super::prompt_device_rows::PromptDeviceFinal,
        draft_kv: &super::super::super::super::prompt_device_rows::OriginalDraftKvPending,
        sample: &super::super::super::super::output::OriginalPromptSample,
    ) -> Result<()> {
        self.validate_final(completed)?;
        sample.validate(binding, completed, self)?;
        draft_kv.validate(binding, self, completed)?;
        if draft_kv.last_next(binding, self, completed)? != sample.next() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// A GDN slot holds a prior valid at the end position, and a non-GDN slot holds none: whether it is required.
    fn publish_gdn_slot(&self, gdn: &Option<GdnPrior>, slot: usize, end: Position) -> Result<bool> {
        if self.session.gdn_layers[slot] {
            let layer = LayerId::new(slot as u64, self.session.binding.layer_dimension())?;
            gdn.as_ref().ok_or(Error::IdentityMismatch)?.validate(
                &self.session.binding,
                &self.session.gdn_owner,
                layer,
                end,
            )?;
            Ok(true)
        } else if gdn.is_some() {
            Err(Error::IdentityMismatch)
        } else {
            Ok(false)
        }
    }
    /// The seal covers the window and continues the resident witness of `slot` to the end position.
    fn check_qsa_seal(
        &self,
        (binding, dense): (&ModelBinding, &DenseWeightCache<'driver>),
        seal: &ResidentQsaSeal<'driver>,
        (layer, slot): (LayerId, usize),
    ) -> Result<()> {
        let owners = ResidentQsaOwners { binding, cache: dense, session: self.session };
        seal.validate_for(owners, layer, self.phase.first, self.tokens.len())?;
        let prior = self.session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        if !seal.previous_matches(prior) {
            return Err(Error::IdentityMismatch);
        }
        seal.next_prior().validate_for_session(binding, self.session, layer, self.phase.end)
    }
    /// A QSA slot holds a seal continuing the resident witness to the end position over a live layer, and a
    /// non-QSA slot holds neither seal nor layer: whether it is required.
    fn publish_qsa_slot(
        &self,
        (binding, dense): (&ModelBinding, &DenseWeightCache<'driver>),
        (layer_slot, seal): (&Option<ResidentQsaLayer<'driver>>, &Option<ResidentQsaSeal<'driver>>),
        slot: usize,
    ) -> Result<bool> {
        if !self.session.qsa_layers[slot] {
            return if seal.is_some() || layer_slot.is_some() { Err(Error::IdentityMismatch) } else { Ok(false) };
        }
        let layer = LayerId::new(slot as u64, self.session.binding.layer_dimension())?;
        let seal = seal.as_ref().ok_or(Error::IdentityMismatch)?;
        self.check_qsa_seal((binding, dense), seal, (layer, slot))?;
        if layer_slot.is_none() {
            return Err(Error::IdentityMismatch);
        }
        Ok(true)
    }
    /// Every slot is valid at the end position and exactly the required GDN and QSA slots were completed.
    fn validate_publish_slots(
        &self,
        (binding, dense): (&ModelBinding, &DenseWeightCache<'driver>),
        layers: &[Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        (ple, gdn, qsa): (
            &Option<PlePrior>,
            &[Option<GdnPrior>; STATE_CAPACITY],
            &[Option<ResidentQsaSeal<'driver>>; STATE_CAPACITY],
        ),
        end: Position,
    ) -> Result<()> {
        if self.session.ple_required {
            ple.as_ref().ok_or(Error::IdentityMismatch)?.validate(
                &self.session.binding,
                &self.session.ple_owner,
                end,
            )?;
        }
        let mut required_gdn = 0u64;
        let mut required_qsa = 0u64;
        for slot in 0..STATE_CAPACITY {
            required_gdn |= u64::from(self.publish_gdn_slot(&gdn[slot], slot, end)?) << slot;
            required_qsa |=
                u64::from(self.publish_qsa_slot((binding, dense), (&layers[slot], &qsa[slot]), slot)?) << slot;
        }
        if self.gdn_completed.get() != required_gdn || self.qsa_completed.get() != required_qsa {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Prepare one publication permit per resident layer from its seal; none is published yet.
    fn prepare_permits<'l>(
        &self,
        (binding, dense): (&ModelBinding, &DenseWeightCache<'driver>),
        layers: &'l mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        qsa: &mut [Option<ResidentQsaSeal<'driver>>; STATE_CAPACITY],
    ) -> Result<Vec<(usize, ResidentQsaPublication<'l, 'driver>)>> {
        let mut permits = Vec::new();
        permits.try_reserve_exact(binding.dims().qsa_layers()).map_err(|_| Error::InputAllocation)?;
        for (slot, layer) in layers.iter_mut().enumerate() {
            if let Some(layer) = layer {
                let seal = qsa[slot].take().ok_or(Error::IdentityMismatch)?;
                permits.push((slot, layer.prepare_publication(binding, dense, self.session, seal)?));
            }
        }
        if permits.len() != binding.dims().qsa_layers() {
            return Err(Error::IdentityMismatch);
        }
        Ok(permits)
    }
    /// No fallible operation after the first canonical assignment.
    fn install_published(
        &mut self,
        ple: Option<PlePrior>,
        gdn: [Option<GdnPrior>; STATE_CAPACITY],
        resident: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
    ) {
        self.session.ple_state = ple;
        self.session.gdn_states = gdn;
        self.session.qsa_states = std::array::from_fn(|_| None);
        self.session.resident_qsa_states = resident;
        self.session.predecessors = self.predecessors;
        self.session.next_position = self.phase.end;
        self.phase.phase.set(DevicePhase::Published);
    }
    /// Validate every real layer seal before preparing any publication. All
    /// twelve affine permits then perform only infallible state assignment.
    /// No host QsaIndexPrior is fabricated from an end-only resident checkpoint.
    pub(in crate::qwen_forward) fn publish(
        &mut self,
        weights: PromptWeights<'_, 'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        publication: PromptPublication<'_>,
        draft: &mut draft::OriginalDraftSession<'driver>,
    ) -> Result<(TargetStepOrigin, Option<TokenId>)> {
        let PromptWeights { binding, dense } = weights;
        let PromptPublication { completed, draft_kv, sample } = publication;
        self.validate_publish_inputs(binding, completed, draft_kv, sample)?;
        let draft_permit = draft.prepare_publication(binding, self, draft_kv.completed())?;
        let end = Position::new(self.phase.end, self.session.binding.position_dimension())?;
        let ple = self.next_ple.get_mut().clone();
        let gdn = self.next_gdn.get_mut().clone();
        let mut qsa = std::mem::replace(self.next_qsa.get_mut(), std::array::from_fn(|_| None));
        self.validate_publish_slots((binding, dense), layers, (&ple, &gdn, &qsa), end)?;
        let permits = self.prepare_permits((binding, dense), layers, &mut qsa)?;
        self.session.complete_cuda()?;
        let mut resident = std::array::from_fn(|_| None);
        for (slot, permit) in permits {
            resident[slot] = Some(permit.publish_validated());
        }
        self.install_published(ple, gdn, resident);
        let actual = super::super::super::checkpoint::committed_origin(self.session);
        draft_permit.publish_validated(actual.clone());
        Ok((actual, sample.emitted()))
    }
}
