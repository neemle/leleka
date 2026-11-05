//! Moved out of the parent module by STRA-338: impl QwenStepTxn.

#[allow(unused_imports)]
use super::*;


impl<'driver> QwenStepTxn<'_, 'driver> {
    pub(in super::super) fn token(&self) -> TokenId {
        self.token
    }

    pub(in super::super) fn position(&self) -> Position {
        self.position
    }

    // Private actual transaction identity for a retained GR scratch handoff.
    // Numeric/token equality after rollback can never recreate this owner.
    pub(in super::super) fn residual_handoff_owner(&self) -> Result<Rc<()>> {
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        Ok(Rc::clone(self.residual_handoff.get_or_init(|| Rc::new(()))))
    }

    pub(in super::super) fn validate_projection_branch(&self, origin: &TargetStepOrigin) -> Result<()> {
        self.check_owner()?;
        origin.validate_projection_branch(self.session)
    }

    pub(in super::super) fn validate_binding(&self, binding: &BindingIdentity) -> Result<()> {
        self.check_owner()?;
        if !self.binding.matches(binding) || !self.session.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Borrow the session's actual device owner after transaction identity
    /// checks. Returned buffers remain bounded by this Context borrow.
    pub(in super::super) fn cuda_context(&self) -> Result<&Context<'driver>> {
        self.validate_binding(&self.session.binding)?;
        if self.session.cuda_failed {
            return Err(Error::CudaExecution);
        }
        self.session
            .cuda
            .as_deref()
            .ok_or(Error::Unsupported(Stage::Session))
    }

    /// Validate the complete bounded identities before any input artifact row
    /// is read. Positions are strictly sequential within a session.
    pub(in super::super) fn validate_input(&self, token: TokenId, position: Position) -> Result<()> {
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
    pub(in super::super) fn input_predecessors(&self) -> Result<[i32; 2]> {
        self.check_owner()?;
        Ok(self.session.predecessors)
    }

    /// Retain fully validated input privately until all forward stages and
    /// output checks succeed. It never updates committed history.
    pub(in super::super) fn stage_input(&mut self, input: InputReady) -> Result<Rc<InputReady>> {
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

    pub(in super::super) fn input(&self) -> Result<Rc<InputReady>> {
        self.check_owner()?;
        self.input
            .as_ref()
            .map(Rc::clone)
            .ok_or(Error::Unsupported(Stage::Input))
    }

    pub(super) fn ple_layer(&self) -> Result<LayerId> {
        self.check_owner()?;
        if !self.session.ple_required {
            return Err(Error::InvalidLayer);
        }
        LayerId::new(1, Dimension::new(u64::from(self.session.layer_count))?)
    }

    /// PLE history is an immutable producer snapshot. A zero history is only
    /// allowed before the first committed token of a fresh or reset session.
    pub(in super::super) fn ple_prior(&mut self) -> Result<PlePrior> {
        self.ple_layer()?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.ple_prior.is_none() {
            let prior = match &self.session.ple_state {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => {
                    PlePrior::zero(self.binding.clone(), &self.session.ple_owner)?
                }
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.ple_owner, self.position)?;
            self.ple_prior = Some(prior);
        }
        self.ple_prior.clone().ok_or(Error::IdentityMismatch)
    }

    pub(in super::super) fn validate_ple_prior(&self, prior: &PlePrior) -> Result<()> {
        self.ple_layer()?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        prior.validate(&self.binding, &self.session.ple_owner, self.position)?;
        if !self
            .ple_prior
            .as_ref()
            .is_some_and(|current| current.same_state(prior))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super) fn stage_ple(&mut self, prior: &PlePrior, pending: PlePending) -> Result<()> {
        self.validate_ple_prior(prior)?;
        pending.validate(
            prior,
            TokenLayer::new(self.token, self.position, self.ple_layer()?),
        )?;
        if self.ple_pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.ple_pending = Some(pending);
        Ok(())
    }

    pub(super) fn gdn_slot(&self, layer: LayerId) -> Result<usize> {
        self.check_owner()?;
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(self.session.layer_count))?,
        )?;
        let index = layer.get() as usize;
        if expected != layer || index >= STATE_CAPACITY || !self.session.gdn_layers[index] {
            return Err(Error::InvalidLayer);
        }
        Ok(index)
    }

    pub(in super::super) fn gdn_prior(&mut self, layer: LayerId) -> Result<GdnPrior> {
        let index = self.gdn_slot(layer)?;
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.gdn_priors[index].is_none() {
            let prior = match &self.session.gdn_states[index] {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => {
                    GdnPrior::zero(self.binding.clone(), &self.session.gdn_owner, layer)?
                }
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.gdn_owner, layer, self.position)?;
            self.gdn_priors[index] = Some(prior);
        }
        Ok(self.gdn_priors[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .clone())
    }

    pub(in super::super) fn validate_gdn_prior(&self, prior: &GdnPrior, layer: LayerId) -> Result<()> {
        let index = self.gdn_slot(layer)?;
        self.validate_binding(&self.session.binding)?;
        prior.validate(&self.binding, &self.session.gdn_owner, layer, self.position)?;
        if !self.gdn_priors[index]
            .as_ref()
            .is_some_and(|current| current.same_state(prior))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super) fn stage_gdn(&mut self, prior: &GdnPrior, pending: GdnPending) -> Result<()> {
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

    pub(super) fn qsa_slot(&self, layer: LayerId) -> Result<usize> {
        self.check_owner()?;
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(self.session.layer_count))?,
        )?;
        let index = layer.get() as usize;
        if expected != layer || index >= STATE_CAPACITY || !self.session.qsa_layers[index] {
            return Err(Error::InvalidLayer);
        }
        Ok(index)
    }

    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in super::super) fn native_qsa_prior(&mut self,layer:LayerId,
        kv:&leleka_cuda_driver::QsaPromptKv<'_>)->Result<QsaIndexPrior> {
        kv.validate_context(self.cuda_context()?).map_err(super::super::qsa_index::driver_error)?;
        let index=self.qsa_slot(layer)?;
        let prior=self.qsa_prior(layer)?;
        if !prior.has_native_kv() {
            // Only the genuine empty current session can create its initial
            // snapshot from this real KV owner. Existing FP16 state never migrates.
            if self.position.get()!=0 || prior.next_position()!=0
                || self.session.qsa_states[index].is_some() || self.qsa_pending[index].is_some()
            {return Err(Error::IdentityMismatch);}
            self.qsa_priors[index]=Some(QsaIndexPrior::empty_native(self.binding.clone(),
                &self.session.qsa_owner,layer,kv)?);
        }
        let prior=self.qsa_priors[index].as_ref().ok_or(Error::IdentityMismatch)?.clone();
        self.validate_qsa_prior(&prior,layer)?;
        prior.native_snapshot(kv)?;Ok(prior)
    }

    pub(in super::super) fn qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let index = self.qsa_slot(layer)?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.session.resident_qsa_states[index].is_some(){return Err(Error::Unsupported(Stage::QsaIndex));}
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.qsa_priors[index].is_none() {
            let prior = match &self.session.qsa_states[index] {
                Some(prior) => prior.clone(),
                None if self.position.get() == 0 => {
                    QsaIndexPrior::empty(self.binding.clone(), &self.session.qsa_owner, layer)?
                }
                None => return Err(Error::IdentityMismatch),
            };
            prior.validate(&self.binding, &self.session.qsa_owner, layer, self.position)?;
            self.qsa_priors[index] = Some(prior);
        }
        Ok(self.qsa_priors[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .clone())
    }

    pub(in super::super) fn validate_qsa_prior(&self, prior: &QsaIndexPrior, layer: LayerId) -> Result<()> {
        let index = self.qsa_slot(layer)?;
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if self.session.resident_qsa_states[index].is_some(){return Err(Error::Unsupported(Stage::QsaIndex));}
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        prior.validate(&self.binding, &self.session.qsa_owner, layer, self.position)?;
        if !self.qsa_priors[index]
            .as_ref()
            .is_some_and(|current| current.same_state(prior))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super) fn stage_qsa(&mut self, prior: &QsaIndexPrior, pending: QsaPending) -> Result<()> {
        let layer = pending.layer();
        self.validate_qsa_prior(prior, layer)?;
        pending.validate(prior, TokenLayer::new(self.token, self.position, layer))?;
        let index = self.qsa_slot(layer)?;
        if self.qsa_pending[index].is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.qsa_pending[index] = Some(pending);
        Ok(())
    }

    /// Only a producer-owned completed FFN residual proves a layer complete.
    pub(in super::super) fn mark_layer_complete(&mut self, residual: &InjectedResidual) -> Result<()> {
        self.validate_binding(&self.session.binding)?;
        let identity = residual.identity();
        residual.validate_origin(&self.binding, GrRole::Ffn(identity.layer().get()))?;
        self.validate_layer_completion(identity)?;
        self.completed_layers = self
            .completed_layers
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        Ok(())
    }

    pub(super) fn validate_layer_completion(&self, identity: TokenLayer) -> Result<()> {
        self.validate_input(identity.token(), identity.position())?;
        if self.forward_output.is_some() || identity.layer().get() != self.completed_layers {
            return Err(Error::IdentityMismatch);
        }
        let layer = LayerId::new(
            u64::from(self.completed_layers),
            Dimension::new(u64::from(self.session.layer_count))?,
        )?;
        if layer != identity.layer() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Finite logits and greedy selection are required after every bound layer.
    pub(in super::super) fn finish_forward(&mut self, logits: FiniteLogits) -> Result<TokenId> {
        self.validate_binding(&self.session.binding)?;
        if self.forward_output.is_some() || self.prefill_finished {
            return Err(Error::IdentityMismatch);
        }
        if self.completed_layers != self.session.layer_count || self.session.layer_count == 0 {
            return Err(Error::Unsupported(Stage::Executor));
        }
        logits.validate_for(&self.binding, self.token, self.position)?;
        let output = greedy(logits)?;
        self.forward_output = Some(output);
        Ok(output)
    }

    /// Known-next prefill completes all bound layers without manufacturing logits.
    /// Only the actual final FFN producer can certify this distinct completion.
    pub(in super::super) fn finish_prefill(&mut self, residual: &InjectedResidual) -> Result<()> {
        self.validate_binding(&self.session.binding)?;
        if self.session.layer_count == 0
            || self.completed_layers != self.session.layer_count
            || self.forward_output.is_some()
            || self.prefill_finished
        {
            return Err(Error::Unsupported(Stage::Executor));
        }
        residual.validate_origin(&self.binding, GrRole::Ffn(self.session.layer_count - 1))?;
        let identity = residual.identity();
        self.validate_input(identity.token(), identity.position())?;
        if identity.layer().get() != self.session.layer_count - 1
            || residual.streams().len() != 10240
        {
            return Err(Error::IdentityMismatch);
        }
        if residual.streams().iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        self.prefill_finished = true;
        Ok(())
    }

    /// Publish the input token and advance exactly one position only after
    /// the session-owned executor callback has returned success. Kept private
    /// to this module so a stage cannot commit the shared transaction.
    pub(super) fn commit(self, output: Option<TokenId>) -> Result<()> {
        self.check_owner()?;
        if output.is_none() && (self.session.layer_count == 0 || !self.prefill_finished) {
            return Err(Error::Unsupported(Stage::Executor));
        }
        if self.input.is_none() {
            return Err(Error::Unsupported(Stage::Input));
        }
        let next_position = self.position.get().checked_add(1).ok_or(Error::Overflow)?;
        let token = i32::try_from(self.token.get()).map_err(|_| Error::InvalidToken)?;
        let next_ple = if self.session.ple_required {
            let next = self
                .ple_pending
                .ok_or(Error::Unsupported(Stage::Input))?
                .into_prior();
            if next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            Some(next)
        } else {
            if self.ple_pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
            None
        };
        let mut next_states = self.session.gdn_states.clone();
        for (index, pending) in self.gdn_pending.into_iter().enumerate() {
            if self.session.gdn_layers[index] {
                let next = pending.ok_or(Error::Unsupported(Stage::Gdn))?.into_prior();
                if next.layer().get() as usize != index || next.next_position() != next_position {
                    return Err(Error::IdentityMismatch);
                }
                next_states[index] = Some(next);
            } else if pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        let mut next_qsa = self.session.qsa_states.clone();
        for (index, pending) in self.qsa_pending.into_iter().enumerate() {
            if self.session.qsa_layers[index] {
                let next = pending
                    .ok_or(Error::Unsupported(Stage::QsaIndex))?
                    .into_prior();
                if next.layer().get() as usize != index || next.next_position() != next_position {
                    return Err(Error::IdentityMismatch);
                }
                next_qsa[index] = Some(next);
            } else if pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        if self.session.layer_count > 0 {
            if self.completed_layers != self.session.layer_count {
                return Err(Error::Unsupported(Stage::Executor));
            }
            match output {
                // A token callback without a produced logits/argmax is a skipped
                // forward (Unsupported), distinct from a wrong callback token.
                Some(_) if !self.prefill_finished && self.forward_output.is_none() => {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                Some(value) if !self.prefill_finished && self.forward_output == Some(value) => {}
                None if self.prefill_finished && self.forward_output.is_none() => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        let session = self.session;
        session.complete_cuda()?;
        session.ple_state = next_ple;
        session.gdn_states = next_states;
        session.qsa_states = next_qsa;
        session.predecessors = [session.predecessors[1], token];
        session.next_position = next_position;
        Ok(())
    }

    pub(super) fn check_owner(&self) -> Result<()> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
