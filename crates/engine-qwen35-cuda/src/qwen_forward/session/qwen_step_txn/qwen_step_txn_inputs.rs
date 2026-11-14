//! Inputs and priors of one step transaction: token, position, binding checks, the staged input, and the PLE, GDN and
//! QSA priors with their staging. Nothing here updates committed history.

use super::{
    BindingIdentity, Context, Dimension, Error, GdnPending, GdnPrior, InputReady, LayerId, PlePending, PlePrior,
    Position, QsaIndexPrior, QwenStepTxn, Rc, Result, STATE_CAPACITY, Stage, TargetStepOrigin, TokenId, TokenLayer,
};

impl<'driver> QwenStepTxn<'_, 'driver> {
    pub(in super::super::super) fn token(&self) -> TokenId {
        self.token
    }

    pub(in super::super::super) fn position(&self) -> Position {
        self.position
    }

    // Private actual transaction identity for a retained GR scratch handoff.
    // Numeric/token equality after rollback can never recreate this owner.
    pub(in super::super::super) fn residual_handoff_owner(&self) -> Result<Rc<()>> {
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        Ok(Rc::clone(self.residual_handoff.get_or_init(|| Rc::new(()))))
    }

    pub(in super::super::super) fn validate_projection_branch(&self, origin: &TargetStepOrigin) -> Result<()> {
        self.check_owner()?;
        origin.validate_projection_branch(self.session)
    }

    pub(in super::super::super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        self.check_owner()?;
        if !self.binding.matches(binding) || !self.session.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Borrow the session's actual device owner after transaction identity
    /// checks. Returned buffers remain bounded by this Context borrow.
    pub(in super::super::super) fn cuda_context(&self) -> Result<&Context<'driver>> {
        self.validate_binding(&self.session.binding)?;
        if self.session.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.session.cuda.as_deref().ok_or(Error::Unsupported(Stage::Session))
    }

    /// Validate the complete bounded identities before any input artifact row
    /// is read. Positions are strictly sequential within a session.
    pub(in super::super::super) fn validate_input(&self, token: TokenId, position: Position) -> Result<()> {
        self.check_owner()?;
        if self.token != token || self.position != position {
            return Err(Error::IdentityMismatch);
        }
        if position.get() != self.session.next_position {
            return Err(Error::InvalidPosition);
        }
        Ok(())
    }

    /// Two committed predecessors in oldest-first order, with -1 denoting a
    /// missing token. The current token is not included.
    pub(in super::super::super) fn input_predecessors(&self) -> Result<[i32; 2]> {
        self.check_owner()?;
        Ok(self.session.predecessors)
    }

    /// Retain fully validated input privately until all forward stages and
    /// output checks succeed. It never updates committed history.
    pub(in super::super::super) fn stage_input(&mut self, input: InputReady) -> Result<Rc<InputReady>> {
        self.check_owner()?;
        self.validate_binding(input.binding_identity())?;
        self.validate_input(input.token(), input.position())?;
        if self.input.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let input = Rc::new(input);
        self.input = Some(Rc::clone(&input));
        Ok(input)
    }

    pub(in super::super::super) fn input(&self) -> Result<Rc<InputReady>> {
        self.check_owner()?;
        self.input.as_ref().map(Rc::clone).ok_or(Error::Unsupported(Stage::Input))
    }

    pub(in super::super) fn ple_layer(&self) -> Result<LayerId> {
        self.check_owner()?;
        if !self.session.ple_required {
            return Err(Error::InvalidLayer);
        }
        LayerId::new(1, Dimension::new(u64::from(self.session.layer_count))?)
    }

    /// PLE history is an immutable producer snapshot. A zero history is only
    /// allowed before the first committed token of a fresh or reset session.
    pub(in super::super::super) fn ple_prior(&mut self) -> Result<PlePrior> {
        self.ple_layer()?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.ple_prior.is_none() {
            let prior = match &self.session.ple_state {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => PlePrior::zero(self.binding.clone(), &self.session.ple_owner)?,
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.ple_owner, self.position)?;
            self.ple_prior = Some(prior);
        }
        self.ple_prior.clone().ok_or(Error::IdentityMismatch)
    }

    pub(in super::super::super) fn validate_ple_prior(&self, prior: &PlePrior) -> Result<()> {
        self.ple_layer()?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        prior.validate(&self.binding, &self.session.ple_owner, self.position)?;
        if !self.ple_prior.as_ref().is_some_and(|current| current.same_state(prior)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super::super) fn stage_ple(&mut self, prior: &PlePrior, pending: PlePending) -> Result<()> {
        self.validate_ple_prior(prior)?;
        pending.validate(prior, TokenLayer::new(self.token, self.position, self.ple_layer()?))?;
        if self.ple_pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.ple_pending = Some(pending);
        Ok(())
    }

    pub(in super::super) fn gdn_slot(&self, layer: LayerId) -> Result<usize> {
        self.check_owner()?;
        let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(self.session.layer_count))?)?;
        let index = layer.get() as usize;
        if expected != layer || index >= STATE_CAPACITY || !self.session.gdn_layers[index] {
            return Err(Error::InvalidLayer);
        }
        Ok(index)
    }

    pub(in super::super::super) fn gdn_prior(&mut self, layer: LayerId) -> Result<GdnPrior> {
        let index = self.gdn_slot(layer)?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.gdn_priors[index].is_none() {
            let prior = self.initial_gdn_prior(index, layer)?;
            self.gdn_priors[index] = Some(prior);
        }
        Ok(self.gdn_priors[index].as_ref().ok_or(Error::IdentityMismatch)?.clone())
    }
    /// The session's retained GDN prior of the layer, or the zero prior at position 0; validated at this position.
    fn initial_gdn_prior(&self, index: usize, layer: LayerId) -> Result<GdnPrior> {
        let prior = match &self.session.gdn_states[index] {
            Some(prior) => prior.clone(),
            None if self.position.get() == 0 => GdnPrior::zero(self.binding.clone(), &self.session.gdn_owner, layer)?,
            None => return Err(Error::IdentityMismatch),
        };
        prior.validate(&self.binding, &self.session.gdn_owner, layer, self.position)?;
        Ok(prior)
    }

    pub(in super::super::super) fn validate_gdn_prior(&self, prior: &GdnPrior, layer: LayerId) -> Result<()> {
        let index = self.gdn_slot(layer)?;
        self.validate_binding(&self.session.binding)?;
        prior.validate(&self.binding, &self.session.gdn_owner, layer, self.position)?;
        if !self.gdn_priors[index].as_ref().is_some_and(|current| current.same_state(prior)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super::super) fn stage_gdn(&mut self, prior: &GdnPrior, pending: GdnPending) -> Result<()> {
        let layer = pending.layer();
        self.validate_gdn_prior(prior, layer)?;
        pending.validate(prior, TokenLayer::new(self.token, self.position, layer))?;
        let index = self.gdn_slot(layer)?;
        if self.gdn_pending[index].is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.gdn_pending[index] = Some(pending);
        Ok(())
    }

    pub(in super::super) fn qsa_slot(&self, layer: LayerId) -> Result<usize> {
        self.check_owner()?;
        let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(self.session.layer_count))?)?;
        let index = layer.get() as usize;
        if expected != layer || index >= STATE_CAPACITY || !self.session.qsa_layers[index] {
            return Err(Error::InvalidLayer);
        }
        Ok(index)
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super::super) fn native_qsa_prior(
        &mut self,
        layer: LayerId,
        kv: &leleka_cuda_driver::QsaPromptKv<'_>,
    ) -> Result<QsaIndexPrior> {
        kv.validate_context(self.cuda_context()?).map_err(super::super::super::qsa_index::driver_error)?;
        let index = self.qsa_slot(layer)?;
        let prior = self.qsa_prior(layer)?;
        if !prior.has_native_kv() {
            self.init_native_prior(index, (layer, &prior), kv)?;
        }
        let prior = self.qsa_priors[index].as_ref().ok_or(Error::IdentityMismatch)?.clone();
        self.validate_qsa_prior(&prior, layer)?;
        prior.native_snapshot(kv)?;
        Ok(prior)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn init_native_prior(
        &mut self,
        index: usize,
        (layer, prior): (LayerId, &QsaIndexPrior),
        kv: &leleka_cuda_driver::QsaPromptKv<'_>,
    ) -> Result<()> {
        // Only the genuine empty current session can create its initial
        // snapshot from this real KV owner. Existing FP16 state never migrates.
        if self.position.get() != 0
            || prior.next_position() != 0
            || self.session.qsa_states[index].is_some()
            || self.qsa_pending[index].is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        self.qsa_priors[index] =
            Some(QsaIndexPrior::empty_native(self.binding.clone(), &self.session.qsa_owner, layer, kv)?);
        Ok(())
    }
}
