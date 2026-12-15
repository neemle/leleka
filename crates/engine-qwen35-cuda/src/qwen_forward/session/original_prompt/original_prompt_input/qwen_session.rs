//! Checkpoint, restore and park of a `QwenSession` over its twelve resident QSA layers: saved witnesses are
//! validated, every layer is rolled back (all attempted, the first failure returned), and prefix-cache points and
//! blocks are exported or imported.

use super::{
    DenseWeightCache, Error, GdnPrior, LayerId, ModelBinding, OriginalSessionCheckpoint, ParkedBlock, ParkedLayerSpan,
    ParkedPoint, ParkedPrefix, ParkedSession, PlePrior, PromptWeights, QwenSession, ResidentQsaLayer,
    ResidentQsaOwners, ResidentQsaPrior, Result, STATE_CAPACITY, SpanExport, TargetStepOrigin,
};

type RestoredLayers<'driver> = [Option<ResidentQsaPrior<'driver>>; STATE_CAPACITY];

impl<'driver> QwenSession<'driver> {
    /// Every QSA slot holds a resident witness valid at the session position; every other slot holds none.
    fn check_resident_states(&self, binding: &ModelBinding) -> Result<()> {
        for slot in 0..STATE_CAPACITY {
            if self.qsa_layers[slot] {
                let layer = LayerId::new(slot as u64, self.binding.layer_dimension())?;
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
        Ok(())
    }
    pub(in crate::qwen_forward) fn original_checkpoint(
        &mut self,
        binding: &ModelBinding,
    ) -> Result<OriginalSessionCheckpoint<'driver>> {
        let origin = self.target_origin()?;
        // a checkpoint of lagging recurrent priors would name a state the session does not hold
        let same_model = self.binding.matches(&binding.identity()) && self.layer_count == binding.layer_count();
        if !same_model || self.state_lag.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.check_resident_states(binding)?;
        self.complete_cuda()?;
        Ok(OriginalSessionCheckpoint {
            origin,
            predecessors: self.predecessors,
            ple: self.ple_state.clone(),
            gdn: self.gdn_states.clone(),
            qsa: self.resident_qsa_states.clone(),
        })
    }
    /// One QSA slot: the saved witness validates at the checkpoint position and names the live layer's current prior.
    fn check_restore_slot(
        &self,
        binding: &ModelBinding,
        slot: usize,
        layers: &[Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        prior: &OriginalSessionCheckpoint<'driver>,
    ) -> Result<()> {
        let layer = LayerId::new(slot as u64, self.binding.layer_dimension())?;
        let saved = prior.qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        saved.validate_for_session(binding, self, layer, prior.origin.next_position())?;
        let actual = layers[slot].as_ref().ok_or(Error::IdentityMismatch)?.current();
        if self.resident_qsa_states[slot].as_ref().is_none_or(|current| !current.same_prior(&actual)) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The saved witnesses validate at the checkpoint position and still name the live layers' current priors.
    fn check_restore_slots(
        &self,
        binding: &ModelBinding,
        layers: &[Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        prior: &OriginalSessionCheckpoint<'driver>,
    ) -> Result<()> {
        for slot in 0..STATE_CAPACITY {
            if self.qsa_layers[slot] {
                self.check_restore_slot(binding, slot, layers, prior)?;
            } else if prior.qsa[slot].is_some() || layers[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    /// Roll every resident layer back to its saved witness, attempting all of them; the first failure is returned.
    fn restore_layers(
        &self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        (prior, workspace): (
            &OriginalSessionCheckpoint<'driver>,
            &mut leleka_cuda_driver::NativeBatchWorkspace<'driver>,
        ),
    ) -> Result<(RestoredLayers<'driver>, Option<Error>)> {
        let mut restored = std::array::from_fn(|_| None);
        let mut first_error = None;
        for (slot, layer) in layers.iter_mut().enumerate() {
            if let Some(layer) = layer {
                let saved = prior.qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                let owners = ResidentQsaOwners { binding, cache: dense, session: self };
                match layer.restore(owners, saved, workspace) {
                    Ok(current) => restored[slot] = Some(current),
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
        }
        Ok((restored, first_error))
    }
    /// A layer failure poisons the MTP device state and is the result of the whole operation.
    fn fail_first(&mut self, first_error: Option<Error>) -> Result<()> {
        match first_error {
            Some(error) => {
                self.note_mtp_failure(&error);
                Err(error)
            }
            None => Ok(()),
        }
    }
    /// Every recurrent prior was just replaced: nothing lags any more, and the resident witnesses are the restored
    /// ones.
    fn adopt_restored(
        &mut self,
        (next_position, predecessors): (u64, [i32; 2]),
        (ple, gdn): (Option<PlePrior>, [Option<GdnPrior>; STATE_CAPACITY]),
        restored: RestoredLayers<'driver>,
    ) {
        self.next_position = next_position;
        self.predecessors = predecessors;
        self.ple_state = ple;
        self.gdn_states = gdn;
        self.state_lag = None;
        self.qsa_states = std::array::from_fn(|_| None);
        self.resident_qsa_states = restored;
    }
    /// The checkpoint is on this session's branch, not ahead of it, and the binding matches.
    fn restore_rejected(
        &self,
        binding: &ModelBinding,
        prior: &OriginalSessionCheckpoint<'driver>,
        origin: &TargetStepOrigin,
    ) -> bool {
        !prior.origin.same_branch(origin)
            || prior.origin.next_position() > self.next_position
            || !self.binding.matches(&binding.identity())
    }
    /// Fence the rejected branch before physical rollback. A failed rollback
    /// cannot leave an old capability addressing the partly restored image.
    fn fence_rejected_branch(&mut self) -> Result<()> {
        let generation = self.checkpoint_generation.checked_add(1).ok_or(Error::Overflow)?;
        self.complete_cuda()?;
        self.checkpoint_generation = generation;
        Ok(())
    }
    /// The native batch workspace of the retained context.
    fn restore_workspace<'a>(
        &self,
        binding: &ModelBinding,
        dense: &'a DenseWeightCache<'driver>,
    ) -> Result<std::cell::RefMut<'a, leleka_cuda_driver::NativeBatchWorkspace<'driver>>> {
        let context = dense.retained_context(binding, self.mtp_context()?)?;
        dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn restore_original_checkpoint(
        &mut self,
        binding: &ModelBinding,
        dense: &DenseWeightCache<'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        prior: &OriginalSessionCheckpoint<'driver>,
    ) -> Result<()> {
        let origin = self.target_origin()?;
        if self.restore_rejected(binding, prior, &origin) {
            return Err(Error::IdentityMismatch);
        }
        self.check_restore_slots(binding, layers, prior)?;
        self.fence_rejected_branch()?;
        let mut workspace = self.restore_workspace(binding, dense)?;
        let (restored, first_error) = self.restore_layers(binding, dense, layers, (prior, &mut workspace))?;
        drop(workspace);
        self.fail_first(first_error)?;
        self.complete_cuda()?;
        let (position, predecessors) = (prior.origin.next_position(), prior.predecessors);
        self.adopt_restored((position, predecessors), (prior.ple.clone(), prior.gdn.clone()), restored);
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
        for slot in 0..STATE_CAPACITY {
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
        mode: SpanExport,
    ) -> Result<ParkedBlock> {
        if self.state_lag.is_some() || (first + tokens) as u64 > self.next_position {
            return Err(Error::InvalidPosition);
        }
        let mut out: [Option<ParkedLayerSpan>; STATE_CAPACITY] = std::array::from_fn(|_| None);
        for slot in 0..STATE_CAPACITY {
            match (&layers[slot], self.qsa_layers[slot]) {
                (Some(layer), true) => out[slot] = Some(layer.export_span(first, tokens, mode)?),
                (None, false) => {}
                _ => return Err(Error::IdentityMismatch),
            }
        }
        Ok(ParkedBlock { first_token: first, tokens, layers: out })
    }
    /// The parked point names this session's own layers, fits the context, and every block covers the same layers.
    fn check_import(
        &self,
        binding: &ModelBinding,
        layers: &[Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        point: ParkedPoint<'_>,
    ) -> Result<()> {
        let ParkedPoint { session: parked, blocks } = point;
        self.target_origin()?;
        if !self.binding.matches(&binding.identity())
            || self.layer_count != binding.layer_count()
            || parked.position >= u64::from(binding.input_constants().serving_context_cells())
        {
            return Err(Error::IdentityMismatch);
        }
        for (slot, (&wanted, layer)) in self.qsa_layers.iter().zip(layers).enumerate() {
            if wanted != layer.is_some()
                || wanted != parked.tails[slot].is_some()
                || blocks.iter().any(|b| b.layers[slot].is_some() != wanted)
            {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    /// Write every layer's parked cells and re-mint its witness, attempting all of them; the first failure is returned.
    fn import_layers(
        &self,
        weights: PromptWeights<'_, 'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        point: ParkedPoint<'_>,
        workspace: &mut leleka_cuda_driver::NativeBatchWorkspace<'driver>,
    ) -> Result<(RestoredLayers<'driver>, Option<Error>)> {
        let PromptWeights { binding, dense } = weights;
        let ParkedPoint { session: parked, blocks } = point;
        let mut restored = std::array::from_fn(|_| None);
        let mut first_error = None;
        let end = usize::try_from(parked.position).map_err(|_| Error::Overflow)?;
        for (slot, layer) in layers.iter_mut().enumerate() {
            if let Some(layer) = layer {
                let spans: Vec<&ParkedLayerSpan> = blocks.iter().filter_map(|b| b.layers[slot].as_ref()).collect();
                let tail = parked.tails[slot].as_deref().ok_or(Error::IdentityMismatch)?;
                let owners = ResidentQsaOwners { binding, cache: dense, session: self };
                match layer.import(owners, ParkedPrefix { tail, spans: &spans, end }, workspace) {
                    Ok(current) => restored[slot] = Some(current),
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
        }
        Ok((restored, first_error))
    }
    /// Bump the branch generation, fencing every older checkpoint, after the device is idle.
    fn fence_import_branch(&mut self) -> Result<()> {
        let generation = self.checkpoint_generation.checked_add(1).ok_or(Error::Overflow)?;
        {
            let _p = super::super::super::super::original_serve_profile::span("prefix.import_sync");
            self.complete_cuda()?;
        }
        self.checkpoint_generation = generation;
        Ok(())
    }
    /// The native batch workspace of the retained context, profiled from the workspace lookup on.
    fn import_workspace<'a>(
        &self,
        binding: &ModelBinding,
        dense: &'a DenseWeightCache<'driver>,
    ) -> Result<std::cell::RefMut<'a, leleka_cuda_driver::NativeBatchWorkspace<'driver>>> {
        let context = dense.retained_context(binding, self.mtp_context()?)?;
        let _p = super::super::super::super::original_serve_profile::span("prefix.import_workspace");
        dense.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)
    }
    /// Make the session and the twelve physical layers stand at `parked`, writing the cells of `blocks` (the layers'
    /// cells below the position that no block names must already hold the parked prefix; the caller knows which).
    /// Unlike `restore_original_checkpoint` this accepts a point of ANOTHER lineage, because everything a lineage
    /// witness would vouch for is re-written or re-minted from this session's own owners. The branch generation
    /// is bumped first, fencing every older checkpoint.
    pub(in crate::qwen_forward) fn import_parked(
        &mut self,
        weights: PromptWeights<'_, 'driver>,
        layers: &mut [Option<ResidentQsaLayer<'driver>>; STATE_CAPACITY],
        point: ParkedPoint<'_>,
    ) -> Result<()> {
        let PromptWeights { binding, dense } = weights;
        let parked = point.session;
        self.check_import(binding, layers, point)?;
        self.fence_import_branch()?;
        let mut workspace = self.import_workspace(binding, dense)?;
        let (restored, first_error) = self.import_layers(weights, layers, point, &mut workspace)?;
        drop(workspace);
        self.fail_first(first_error)?;
        self.complete_cuda()?;
        self.adopt_restored((parked.position, parked.predecessors), (parked.ple.clone(), parked.gdn.clone()), restored);
        Ok(())
    }
}
