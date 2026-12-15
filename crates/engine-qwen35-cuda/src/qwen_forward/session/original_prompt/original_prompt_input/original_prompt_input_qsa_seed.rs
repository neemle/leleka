//! The tokenized request owner and the QSA seed of a session: prompt windows, installing the empty seed set into an
//! untouched session, and re-stamping checkpoints onto the session's current branch generation.

use super::{
    Dimension, Error, LayerId, ModelBinding, OriginalPromptInput, OriginalSessionCheckpoint, QsaIndexPrior, QsaOwner,
    QwenSession, Rc, ResidentQsaPrior, Result, STATE_CAPACITY, TokenId,
};

impl OriginalPromptInput {
    pub(in crate::qwen_forward) fn from_tokenized(binding: &ModelBinding, tokens: &[u32]) -> Result<Rc<Self>> {
        if tokens.is_empty() || tokens.len() >= binding.input_constants().serving_context_cells() as usize {
            return Err(Error::InvalidPosition);
        }
        let vocabulary = Dimension::new(248320)?;
        let mut owned = Vec::new();
        owned.try_reserve_exact(tokens.len()).map_err(|_| Error::InputAllocation)?;
        for &token in tokens {
            owned.push(TokenId::new(u64::from(token), vocabulary)?);
        }
        Ok(Rc::new(Self { binding: binding.identity(), tokens: owned.into_boxed_slice() }))
    }
    pub(in crate::qwen_forward) fn len(&self) -> usize {
        self.tokens.len()
    }
    pub(in crate::qwen_forward) fn window(
        &self,
        binding: &ModelBinding,
        first: u64,
        count: usize,
    ) -> Result<&[TokenId]> {
        if !self.binding.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let first = usize::try_from(first).map_err(|_| Error::Overflow)?;
        let end = first.checked_add(count).ok_or(Error::Overflow)?;
        self.tokens.get(first..end).ok_or(Error::InvalidPosition)
    }
}

impl QwenSession<'_> {
    /// Closed owner check for genuine resident QSA producers. Caller-supplied
    /// layer/position metadata cannot substitute the session's actual owner.
    pub(in crate::qwen_forward) fn validate_resident_qsa_owner(&self, owner: &QsaOwner) -> Result<()> {
        self.target_origin()?;
        if !self.qsa_owner.matches(owner) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

impl<'driver> QwenSession<'driver> {
    pub(in crate::qwen_forward) fn original_qsa_seed(
        &self,
        binding: &ModelBinding,
        layer: LayerId,
    ) -> Result<QsaIndexPrior> {
        self.target_origin()?;
        let slot = layer.get() as usize;
        if !self.binding.matches(&binding.identity())
            || self.next_position != 0
            || slot >= self.layer_count as usize
            || !self.qsa_layers[slot]
            || self.qsa_states[slot].is_some()
            || self.resident_qsa_states[slot].is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        QsaIndexPrior::empty(self.binding.clone(), &self.qsa_owner, layer)
    }
    pub(in crate::qwen_forward) fn install_original_qsa_seed(
        &mut self,
        binding: &ModelBinding,
        prior: ResidentQsaPrior<'driver>,
    ) -> Result<()> {
        let slot = prior.layer().get() as usize;
        if self.next_position != 0
            || slot >= self.layer_count as usize
            || !self.qsa_layers[slot]
            || self.qsa_states[slot].is_some()
            || self.resident_qsa_states[slot].is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        prior.validate_for_session(binding, self, prior.layer(), 0)?;
        self.resident_qsa_states[slot] = Some(prior);
        Ok(())
    }
    /// The session is not an empty, untouched session of `binding`'s layers.
    fn seed_set_blocked(&self, binding: &ModelBinding) -> bool {
        self.next_position != 0
            || self.layer_count != binding.layer_count()
            || !self.binding.matches(&binding.identity())
            || self.qsa_states.iter().any(Option::is_some)
            || self.resident_qsa_states.iter().any(Option::is_some)
    }
    /// A QSA slot holds a prior valid at position 0; every other slot holds none.
    fn validate_seed_slots(
        &self,
        binding: &ModelBinding,
        priors: &[Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
    ) -> Result<()> {
        for (slot, (&is_qsa, prior)) in self.qsa_layers.iter().zip(priors).enumerate() {
            if is_qsa {
                let layer = LayerId::new(slot as u64, self.binding.layer_dimension())?;
                prior.as_ref().ok_or(Error::IdentityMismatch)?.validate_for_session(binding, self, layer, 0)?;
            } else if prior.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn install_original_qsa_seed_set(
        &mut self,
        binding: &ModelBinding,
        priors: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY],
    ) -> Result<()> {
        self.target_origin()?;
        if self.seed_set_blocked(binding) {
            return Err(Error::IdentityMismatch);
        }
        self.validate_seed_slots(binding, &priors)?;
        self.complete_cuda()?;
        self.resident_qsa_states = priors;
        Ok(())
    }
}
impl<'driver> OriginalSessionCheckpoint<'driver> {
    /// The empty-prompt checkpoint taken at load, re-stamped onto the session's CURRENT branch generation
    /// (every restore bumps it, which fences old checkpoints). Only the position-0 checkpoint can be
    /// re-stamped: the empty lineage holds no history, so it names the same state on every branch.
    pub(in crate::qwen_forward) fn rebased_empty(&self, session: &QwenSession<'driver>) -> Result<Self> {
        let current = session.target_origin()?;
        if self.origin.next_position() != 0
            || !self.origin.same_session(&current)
            || self.ple.is_some()
            || self.gdn.iter().any(Option::is_some)
        {
            return Err(Error::IdentityMismatch);
        }
        let origin = super::super::super::checkpoint::origin_at(session, 0);
        let mut qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for (target, prior) in qsa.iter_mut().zip(&self.qsa) {
            if let Some(prior) = prior {
                *target = Some(prior.rebased_empty(origin.clone())?);
            }
        }
        Ok(Self { origin, predecessors: [-1, -1], ple: None, gdn: std::array::from_fn(|_| None), qsa })
    }
    /// The position this checkpoint restores to.
    pub(in crate::qwen_forward) fn next_position(&self) -> u64 {
        self.origin.next_position()
    }
    /// A conversation checkpoint (generate.cpp `checkpoint_at`) re-stamped onto the session's CURRENT branch
    /// generation. Every restore bumps the generation, which fences all older checkpoints; the conversation
    /// cache keeps a chain of checkpoints that are prefixes of the tokens the session holds, and a restore to
    /// one of them leaves the positional cells below every other one untouched (generate.cpp: "a checkpoint is
    /// only valid while the positional cells below it still hold ITS tokens"). That token-prefix invariant is
    /// the conversation policy's to keep (`ConversationManager`); this only refuses another session and a
    /// position the session has not reached. The GDN/PLE priors are immutable host images; the resident QSA
    /// priors are re-stamped and their physical index/K-V coverage is checked again when restored.
    pub(in crate::qwen_forward) fn rebased_onto_current(&self, session: &QwenSession<'driver>) -> Result<Self> {
        let current = session.target_origin()?;
        let position = self.origin.next_position();
        if !self.origin.same_session(&current) || position > current.next_position() {
            return Err(Error::IdentityMismatch);
        }
        let origin = super::super::super::checkpoint::origin_at(session, position);
        let mut qsa: [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for (target, prior) in qsa.iter_mut().zip(&self.qsa) {
            if let Some(prior) = prior {
                *target = Some(prior.restamped(origin.clone())?);
            }
        }
        Ok(Self { origin, predecessors: self.predecessors, ple: self.ple.clone(), gdn: self.gdn.clone(), qsa })
    }
}
