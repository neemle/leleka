//! Moved out of the parent module by STRA-338: impl QwenSession, impl ParkedSession, impl ParkedBlock, impl QwenSession.

#[allow(unused_imports)]
use super::*;

impl<'driver> QwenSession<'driver> {
    pub(in crate::qwen_forward) fn original_checkpoint(
        &mut self,
        binding: &ModelBinding,
    ) -> Result<OriginalSessionCheckpoint<'driver>> {
        let origin = self.target_origin()?;
        // a checkpoint of lagging recurrent priors would name a state the session does not hold
        if !self.binding.matches(&binding.identity()) || self.layer_count != 48 || self.state_lag.is_some() {
            return Err(Error::IdentityMismatch);
        }
        for slot in 0..48 {
            if self.qsa_layers[slot] {
                let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
                self.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?.validate_for_session(
                    binding,
                    self,
                    layer,
                    self.next_position,
                )?;
            } else if self.resident_qsa_states[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        self.complete_cuda()?;
        Ok(OriginalSessionCheckpoint {
            origin,
            predecessors: self.predecessors,
            ple: self.ple_state.clone(),
            gdn: self.gdn_states.clone(),
            qsa: self.resident_qsa_states.clone(),
        })
    }
    pub(in crate::qwen_forward) fn restore_original_checkpoint(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        prior: &OriginalSessionCheckpoint<'driver>,
    ) -> Result<()> {
        let origin = self.target_origin()?;
        if !prior.origin.same_branch(&origin)
            || prior.origin.next_position() > self.next_position
            || !self.binding.matches(&binding.identity())
        {
            return Err(Error::IdentityMismatch);
        }
        for slot in 0..48 {
            if self.qsa_layers[slot] {
                let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
                let saved = prior.qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                saved.validate_for_session(binding, self, layer, prior.origin.next_position())?;
                let actual = layers[slot].as_ref().ok_or(Error::IdentityMismatch)?.current();
                if self.resident_qsa_states[slot].as_ref().is_none_or(|current| !current.same_prior(&actual)) {
                    return Err(Error::IdentityMismatch);
                }
            } else if prior.qsa[slot].is_some() || layers[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        let generation = self.checkpoint_generation.checked_add(1).ok_or(Error::Overflow)?;
        self.complete_cuda()?;
        // Fence the rejected branch before physical rollback. A failed rollback
        // cannot leave an old capability addressing the partly restored image.
        self.checkpoint_generation = generation;
        let context = dense.retained_context(binding, self.mtp_context()?)?;
        let mut workspace = dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
        let mut restored = std::array::from_fn(|_| None);
        let mut first_error = None;
        for (slot, layer) in layers.iter_mut().enumerate() {
            if let Some(layer) = layer {
                let saved = prior.qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                match layer.restore(binding, dense, self, saved, &mut workspace) {
                    Ok(current) => restored[slot] = Some(current),
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
        }
        drop(workspace);
        if let Some(error) = first_error {
            self.note_mtp_failure(&error);
            return Err(error);
        }
        self.complete_cuda()?;
        self.next_position = prior.origin.next_position();
        self.predecessors = prior.predecessors;
        self.ple_state = prior.ple.clone();
        self.gdn_states = prior.gdn.clone();
        // every recurrent prior was just replaced from the checkpoint: nothing lags any more
        self.state_lag = None;
        self.qsa_states = std::array::from_fn(|_| None);
        self.resident_qsa_states = restored;
        Ok(())
    }
}
impl ParkedSession {
    pub(in crate::qwen_forward) fn next_position(&self) -> u64 {
        self.position
    }
    /// Host bytes this point pins (priors counted in full even where a neighbouring point shares an image).
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        self.ple.as_ref().map_or(0, PlePrior::host_bytes)
            + self.gdn.iter().flatten().map(GdnPrior::host_bytes).sum::<usize>()
            + self.tails.iter().flatten().map(Vec::len).sum::<usize>()
    }
}
impl ParkedBlock {
    pub(in crate::qwen_forward) fn first_token(&self) -> usize {
        self.first_token
    }
    pub(in crate::qwen_forward) fn tokens(&self) -> usize {
        self.tokens
    }
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        self.layers.iter().flatten().map(ParkedLayerSpan::bytes).sum()
    }
}
impl<'driver> QwenSession<'driver> {
    /// Park the point the session stands at. Same preconditions as `original_checkpoint` (recurrent priors current,
    /// every resident witness valid), and the layers must stand where the session does.
    pub(in crate::qwen_forward) fn park_original(
        &mut self,
        binding: &ModelBinding,
        layers: &[Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
    ) -> Result<ParkedSession> {
        let checkpoint = self.original_checkpoint(binding)?;
        let mut tails: [Option<Vec<u8>>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for slot in 0..48 {
            match (&layers[slot], self.qsa_layers[slot]) {
                (Some(layer), true) => {
                    if self.resident_qsa_states[slot]
                        .as_ref()
                        .is_none_or(|current| !current.same_prior(&layer.current()))
                    {
                        return Err(Error::IdentityMismatch);
                    }
                    tails[slot] = Some(layer.export_tail()?);
                }
                (None, false) => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(ParkedSession {
            position: checkpoint.origin.next_position(),
            predecessors: checkpoint.predecessors,
            ple: checkpoint.ple,
            gdn: checkpoint.gdn,
            tails,
        })
    }
    /// The cells `first..first + tokens` of every resident layer (the session stands at or beyond `first + tokens`).
    pub(in crate::qwen_forward) fn park_block(
        &self,
        layers: &[Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        first: usize,
        tokens: usize,
    ) -> Result<ParkedBlock> {
        if self.state_lag.is_some() || (first + tokens) as u64 > self.next_position {
            return Err(Error::InvalidPosition);
        }
        let mut out: [Option<ParkedLayerSpan>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for slot in 0..48 {
            match (&layers[slot], self.qsa_layers[slot]) {
                (Some(layer), true) => out[slot] = Some(layer.export_span(first, tokens)?),
                (None, false) => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(ParkedBlock { first_token: first, tokens, layers: out })
    }
    /// Make the session and the twelve physical layers stand at `parked`, writing the cells of `blocks` (the layers'
    /// cells below the position that no block names must already hold the parked prefix; the caller knows which).
    /// Unlike `restore_original_checkpoint` this accepts a point of ANOTHER lineage, because everything a lineage
    /// witness would vouch for is re-written or re-minted from this session's own owners. The branch generation
    /// is bumped first, fencing every older checkpoint.
    pub(in crate::qwen_forward) fn import_parked(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        parked: &ParkedSession,
        blocks: &[&ParkedBlock],
    ) -> Result<()> {
        let origin = self.target_origin()?;
        if !self.binding.matches(&binding.identity())
            || self.layer_count != 48
            || parked.position >= u64::from(binding.input_constants().context_length())
        {
            return Err(Error::IdentityMismatch);
        }
        let _ = origin;
        for slot in 0..48 {
            let wanted = self.qsa_layers[slot];
            if wanted != layers[slot].is_some()
                || wanted != parked.tails[slot].is_some()
                || blocks.iter().any(|b| b.layers[slot].is_some() != wanted)
            {
                return Err(Error::IdentityMismatch);
            }
        }
        let generation = self.checkpoint_generation.checked_add(1).ok_or(Error::Overflow)?;
        {
            let _p = super::super::super::super::original_serve_profile::span("prefix.import_sync");
            self.complete_cuda()?;
        }
        self.checkpoint_generation = generation;
        let context = dense.retained_context(binding, self.mtp_context()?)?;
        let mut workspace = {
            let _p = super::super::super::super::original_serve_profile::span("prefix.import_workspace");
            dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?
        };
        let mut restored = std::array::from_fn(|_| None);
        let mut first_error = None;
        let end = usize::try_from(parked.position).map_err(|_| Error::Overflow)?;
        for (slot, layer) in layers.iter_mut().enumerate() {
            if let Some(layer) = layer {
                let spans: Vec<&ParkedLayerSpan> = blocks.iter().filter_map(|b| b.layers[slot].as_ref()).collect();
                let tail = parked.tails[slot].as_deref().ok_or(Error::IdentityMismatch)?;
                match layer.import(binding, dense, self, tail, &spans, end, &mut workspace) {
                    Ok(current) => restored[slot] = Some(current),
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
        }
        drop(workspace);
        if let Some(error) = first_error {
            self.note_mtp_failure(&error);
            return Err(error);
        }
        self.complete_cuda()?;
        self.next_position = parked.position;
        self.predecessors = parked.predecessors;
        self.ple_state = parked.ple.clone();
        self.gdn_states = parked.gdn.clone();
        self.state_lag = None;
        self.qsa_states = std::array::from_fn(|_| None);
        self.resident_qsa_states = restored;
        Ok(())
    }
}
