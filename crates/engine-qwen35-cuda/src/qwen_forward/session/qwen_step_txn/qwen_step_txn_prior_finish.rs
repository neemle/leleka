//! Completion of a step: QSA priors, layer-completion proofs, the finite-logits (or known-next prefill) finish and
//! `commit`, which alone publishes the next priors and advances one position, after the executor callback succeeded.

use super::{
    Dimension, Error, FiniteLogits, GdnPending, GdnPrior, GrRole, InjectedResidual, LayerId, PlePending, PlePrior,
    QsaIndexPrior, QsaPending, QwenSession, QwenStepTxn, Result, STATE_CAPACITY, Stage, TokenId, TokenLayer, greedy,
};

impl<'driver> QwenStepTxn<'_, 'driver> {
    pub(in super::super::super) fn qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let index = self.qsa_slot(layer)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.session.resident_qsa_states[index].is_some() {
            return Err(Error::Unsupported(Stage::QsaIndex));
        }
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        if self.qsa_priors[index].is_none() {
            let prior = self.initial_qsa_prior(index, layer)?;
            self.qsa_priors[index] = Some(prior);
        }
        Ok(self.qsa_priors[index].as_ref().ok_or(Error::IdentityMismatch)?.clone())
    }
    /// The session's retained QSA prior of the layer, or the empty prior at position 0; validated at this position.
    fn initial_qsa_prior(&self, index: usize, layer: LayerId) -> Result<QsaIndexPrior> {
        let prior = match &self.session.qsa_states[index] {
            Some(prior) => prior.clone(),
            None if self.position.get() == 0 => {
                QsaIndexPrior::empty(self.binding.clone(), &self.session.qsa_owner, layer)?
            }
            None => return Err(Error::IdentityMismatch),
        };
        prior.validate(&self.binding, &self.session.qsa_owner, layer, self.position)?;
        Ok(prior)
    }

    pub(in super::super::super) fn validate_qsa_prior(&self, prior: &QsaIndexPrior, layer: LayerId) -> Result<()> {
        let index = self.qsa_slot(layer)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.session.resident_qsa_states[index].is_some() {
            return Err(Error::Unsupported(Stage::QsaIndex));
        }
        self.validate_binding(&self.session.binding)?;
        self.validate_input(self.token, self.position)?;
        prior.validate(&self.binding, &self.session.qsa_owner, layer, self.position)?;
        if !self.qsa_priors[index].as_ref().is_some_and(|current| current.same_state(prior)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in super::super::super) fn stage_qsa(&mut self, prior: &QsaIndexPrior, pending: QsaPending) -> Result<()> {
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
    pub(in super::super::super) fn mark_layer_complete(&mut self, residual: &InjectedResidual) -> Result<()> {
        self.validate_binding(&self.session.binding)?;
        let identity = residual.identity();
        residual.validate_origin(&self.binding, GrRole::Ffn(identity.layer().get()))?;
        self.validate_layer_completion(identity)?;
        self.completed_layers = self.completed_layers.checked_add(1).ok_or(Error::Overflow)?;
        Ok(())
    }

    pub(in super::super) fn validate_layer_completion(&self, identity: TokenLayer) -> Result<()> {
        self.validate_input(identity.token(), identity.position())?;
        if self.forward_output.is_some() || identity.layer().get() != self.completed_layers {
            return Err(Error::IdentityMismatch);
        }
        let layer =
            LayerId::new(u64::from(self.completed_layers), Dimension::new(u64::from(self.session.layer_count))?)?;
        if layer != identity.layer() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    /// Finite logits and greedy selection are required after every bound layer.
    pub(in super::super::super) fn finish_forward(&mut self, logits: FiniteLogits) -> Result<TokenId> {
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
    pub(in super::super::super) fn finish_prefill(&mut self, residual: &InjectedResidual) -> Result<()> {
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
        self.check_prefill_residual(residual, identity)?;
        self.prefill_finished = true;
        Ok(())
    }
    /// The final FFN residual sits at the last layer, is the full ten-stream width and is finite.
    fn check_prefill_residual(&self, residual: &InjectedResidual, identity: TokenLayer) -> Result<()> {
        let width = self.session.binding.dims().hc_width();
        if identity.layer().get() != self.session.layer_count - 1 || residual.streams().len() != width {
            return Err(Error::IdentityMismatch);
        }
        if residual.streams().iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    /// Publish the input token and advance exactly one position only after
    /// the session-owned executor callback has returned success. Kept private
    /// to this module so a stage cannot commit the shared transaction.
    pub(in super::super) fn commit(self, output: Option<TokenId>) -> Result<()> {
        self.check_commit_inputs(output)?;
        let next_position = self.position.get().checked_add(1).ok_or(Error::Overflow)?;
        let token = i32::try_from(self.token.get()).map_err(|_| Error::InvalidToken)?;
        let next_ple = next_ple(self.session.ple_required, self.ple_pending, next_position)?;
        let next_states = next_gdn(self.session, self.gdn_pending, next_position)?;
        let next_qsa = next_qsa(self.session, self.qsa_pending, next_position)?;
        check_forward_output(
            self.session,
            self.completed_layers,
            (self.prefill_finished, self.forward_output),
            output,
        )?;
        let session = self.session;
        session.complete_cuda()?;
        session.ple_state = next_ple;
        session.gdn_states = next_states;
        session.qsa_states = next_qsa;
        session.predecessors = [session.predecessors[1], token];
        session.next_position = next_position;
        Ok(())
    }

    /// The commit is issued by the owning thread, with a produced token or a finished prefill, over a real input.
    fn check_commit_inputs(&self, output: Option<TokenId>) -> Result<()> {
        self.check_owner()?;
        if output.is_none() && (self.session.layer_count == 0 || !self.prefill_finished) {
            return Err(Error::Unsupported(Stage::Executor));
        }
        if self.input.is_none() {
            return Err(Error::Unsupported(Stage::Input));
        }
        Ok(())
    }

    pub(in super::super) fn check_owner(&self) -> Result<()> {
        if self.owner_thread != std::thread::current().id() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

/// The PLE prior after this step: required exactly when the session carries PLE, and at the next position.
fn next_ple(required: bool, pending: Option<PlePending>, next_position: u64) -> Result<Option<PlePrior>> {
    if !required {
        return if pending.is_some() { Err(Error::IdentityMismatch) } else { Ok(None) };
    }
    let next = pending.ok_or(Error::Unsupported(Stage::Input))?.into_prior();
    if next.next_position() != next_position {
        return Err(Error::IdentityMismatch);
    }
    Ok(Some(next))
}
/// The GDN priors after this step: one per GDN layer at the next position, none for any other layer.
fn next_gdn(
    session: &QwenSession<'_>,
    pending: [Option<GdnPending>; STATE_CAPACITY],
    next_position: u64,
) -> Result<[Option<GdnPrior>; STATE_CAPACITY]> {
    let mut next_states = session.gdn_states.clone();
    for (index, pending) in pending.into_iter().enumerate() {
        if session.gdn_layers[index] {
            let next = pending.ok_or(Error::Unsupported(Stage::Gdn))?.into_prior();
            if next.layer().get() as usize != index || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            next_states[index] = Some(next);
        } else if pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
    }
    Ok(next_states)
}
/// The QSA index priors after this step: one per QSA layer at the next position, none for any other layer.
fn next_qsa(
    session: &QwenSession<'_>,
    pending: [Option<QsaPending>; STATE_CAPACITY],
    next_position: u64,
) -> Result<[Option<QsaIndexPrior>; STATE_CAPACITY]> {
    let mut next_qsa = session.qsa_states.clone();
    for (index, pending) in pending.into_iter().enumerate() {
        if session.qsa_layers[index] {
            let next = pending.ok_or(Error::Unsupported(Stage::QsaIndex))?.into_prior();
            if next.layer().get() as usize != index || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            next_qsa[index] = Some(next);
        } else if pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
    }
    Ok(next_qsa)
}
/// A bound session must have completed every layer, and the callback token must match the forward output.
fn check_forward_output(
    session: &QwenSession<'_>,
    completed_layers: u32,
    (prefill_finished, forward_output): (bool, Option<TokenId>),
    output: Option<TokenId>,
) -> Result<()> {
    if session.layer_count > 0 {
        if completed_layers != session.layer_count {
            return Err(Error::Unsupported(Stage::Executor));
        }
        check_output_token((prefill_finished, forward_output), output)?;
    }
    Ok(())
}
/// The callback token matches the forward output (or, for a finished prefill, there is no token at all).
fn check_output_token(
    (prefill_finished, forward_output): (bool, Option<TokenId>),
    output: Option<TokenId>,
) -> Result<()> {
    match output {
        // A token callback without a produced logits/argmax is a skipped
        // forward (Unsupported), distinct from a wrong callback token.
        Some(_) if !prefill_finished && forward_output.is_none() => Err(Error::Unsupported(Stage::Executor)),
        Some(value) if !prefill_finished && forward_output == Some(value) => Ok(()),
        None if prefill_finished && forward_output.is_none() => Ok(()),
        _ => Err(Error::IdentityMismatch),
    }
}
