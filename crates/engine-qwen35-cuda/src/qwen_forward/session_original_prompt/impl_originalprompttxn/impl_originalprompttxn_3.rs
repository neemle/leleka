//! Moved out of the parent module by STRA-338: impl OriginalPromptTxn (3).

#[allow(unused_imports)]
use super::*;

impl<'session, 'driver> OriginalPromptTxn<'session, 'driver> {
    /// Validate every real layer seal before preparing any publication. All
    /// twelve affine permits then perform only infallible state assignment.
    /// No host QsaIndexPrior is fabricated from an end-only resident checkpoint.
    pub(in crate::qwen_forward) fn publish(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        completed: &super::super::super::super::prompt_device_rows::PromptDeviceFinal,
        draft: &mut draft::OriginalDraftSession<'driver>,
        draft_kv: &super::super::super::super::prompt_device_rows::OriginalDraftKvPending,
        sample: &super::super::super::super::output::OriginalPromptSample,
    ) -> Result<(TargetStepOrigin, Option<TokenId>)> {
        self.validate_final(completed)?;
        sample.validate(binding, completed, self)?;
        draft_kv.validate(binding, self, completed)?;
        if draft_kv.last_next(binding, self, completed)? != sample.next() {
            return Err(Error::IdentityMismatch);
        }
        let draft_permit = draft.prepare_publication(binding, self, draft_kv.completed())?;
        let end = Position::new(self.phase.end, crate::qwen_forward::contract::position_dimension())?;
        let ple = self.next_ple.get_mut().clone();
        let gdn = self.next_gdn.get_mut().clone();
        let mut qsa = std::mem::replace(self.next_qsa.get_mut(), std::array::from_fn(|_| None));
        if self.session.ple_required {
            ple.as_ref().ok_or(Error::IdentityMismatch)?.validate(
                &self.session.binding,
                &self.session.ple_owner,
                end,
            )?;
        }
        let mut required_gdn = 0u64;
        let mut required_qsa = 0u64;
        for slot in 0..48 {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
            if self.session.gdn_layers[slot] {
                required_gdn |= 1 << slot;
                gdn[slot].as_ref().ok_or(Error::IdentityMismatch)?.validate(
                    &self.session.binding,
                    &self.session.gdn_owner,
                    layer,
                    end,
                )?;
            } else if gdn[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            if self.session.qsa_layers[slot] {
                required_qsa |= 1 << slot;
                let seal = qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                seal.validate_for(binding, dense, self.session, layer, self.phase.first, self.tokens.len())?;
                let prior = self.session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                if !seal.previous_matches(prior) {
                    return Err(Error::IdentityMismatch);
                }
                seal.next_prior().validate_for_session(binding, self.session, layer, self.phase.end)?;
                if layers[slot].is_none() {
                    return Err(Error::IdentityMismatch);
                }
            } else if qsa[slot].is_some() || layers[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        if self.gdn_completed.get() != required_gdn || self.qsa_completed.get() != required_qsa {
            return Err(Error::IdentityMismatch);
        }
        let output = sample.emitted();
        let mut permits = Vec::new();
        permits.try_reserve_exact(12).map_err(|_| Error::InputAllocation)?;
        for (slot, layer) in layers.iter_mut().enumerate() {
            if let Some(layer) = layer {
                let seal = qsa[slot].take().ok_or(Error::IdentityMismatch)?;
                permits.push((slot, layer.prepare_publication(binding, dense, self.session, seal)?));
            }
        }
        if permits.len() != 12 {
            return Err(Error::IdentityMismatch);
        }
        self.session.complete_cuda()?;
        let mut resident = std::array::from_fn(|_| None);
        for (slot, permit) in permits {
            resident[slot] = Some(permit.publish_validated());
        }
        // No fallible operation after the first canonical assignment.
        self.session.ple_state = ple;
        self.session.gdn_states = gdn;
        self.session.qsa_states = std::array::from_fn(|_| None);
        self.session.resident_qsa_states = resident;
        self.session.predecessors = self.predecessors;
        self.session.next_position = self.phase.end;
        self.phase.phase.set(DevicePhase::Published);
        let actual = super::super::super::checkpoint::committed_origin(self.session);
        draft_permit.publish_validated(actual.clone());
        Ok((actual, output))
    }
}
