//! Row ids, positions and residual witnesses of a chunk transaction (what an MTP draft reads), the begin and finish
//! of a GDN chunk, and the stage view of one row.

use super::{
    ChunkRowResidual, Error, GdnChunkAnchor, GdnChunkJournal, GdnChunkSeal, GdnChunkStart, GdnPrior, LayerId,
    ModelBinding, Position, QsaIndexPrior, QwenChunkTxn, QwenSession, Rc, Result, Row, STATE_CAPACITY, Stage,
    TargetStepOrigin, TokenId,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// The attention phase of this layer is open at the first row and the retained QSA prior is the one asked for.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn qsa_prior_mismatch(&self, layer: LayerId, prior: &QsaIndexPrior, span: (usize, usize)) -> bool {
        let (first, end) = span;
        let slot = layer.get() as usize;
        slot >= STATE_CAPACITY
            || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get()
            || self.next_row != first
            || self.attention.layer != Some(layer)
            || self.attention.next != end
            || self.batch.layer.is_some()
            || self.attention.authorized.is_some()
            || self.next_qsa[slot].as_ref().is_none_or(|actual| !actual.same_state(prior))
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prompt_qsa_prior(
        &self,
        layer: LayerId,
        prior: &QsaIndexPrior,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        if self.qsa_prior_mismatch(layer, prior, (first, end)) {
            return Err(Error::IdentityMismatch);
        }
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)
    }
    pub(in crate::qwen_forward) fn original_session(&self) -> Result<&QwenSession<'driver>> {
        self.check()?;
        Ok(self.session)
    }
    pub(in crate::qwen_forward) fn rows(&self) -> &[ChunkRowResidual] {
        &self.witnesses
    }
    pub(in crate::qwen_forward) fn start_position(&self) -> u64 {
        self.session.next_position
    }
    pub(in crate::qwen_forward) fn end_position(&self) -> u64 {
        self.end
    }
    pub(in crate::qwen_forward) fn with_mtp_row(
        &mut self,
        witness: &ChunkRowResidual,
        execute: impl FnOnce(&mut QwenSession<'driver>, Position, TokenId, &[f32], TargetStepOrigin) -> Result<()>,
    ) -> Result<()> {
        let (_, position, next, streams) = self.validate_row(witness)?;
        let next = next.ok_or(Error::Unsupported(Stage::Executor))?;
        let origin = self.origin.clone();
        let result = execute(self.session, position, next, streams, origin);
        if let Err(error) = result {
            self.session.note_mtp_failure(&error);
            self.aborted = true;
            return Err(error);
        }
        self.validate_row(witness)?;
        Ok(())
    }
    /// The witness belongs to this finished, non-GDN-chunk transaction and its step origin is still live.
    fn check_witness(&self, witness: &ChunkRowResidual) -> Result<()> {
        if self.gdn_chunk.is_some()
            || !self.finished
            || !witness.binding.matches(&self.session.binding)
            || !Rc::ptr_eq(&witness.chunk, &self.chunk)
            || !witness.origin.same_prefix(&self.origin)
        {
            return Err(Error::IdentityMismatch);
        }
        witness.origin.validate(self.session)
    }
    /// The witness row index inside this transaction, from its position.
    fn witness_index(&self, witness: &ChunkRowResidual) -> Result<usize> {
        usize::try_from(witness.position.get().checked_sub(self.session.next_position).ok_or(Error::InvalidPosition)?)
            .map_err(|_| Error::Overflow)
    }
    /// The witness matches the recorded row and expected next token, and its streams are finite.
    fn witness_row_matches(&self, witness: &ChunkRowResidual, index: usize, row: &Row) -> bool {
        let expected_next = self.rows.get(index + 1).map(|r| r.token).or(self.known_next);
        row.token == witness.token
            && row.position == witness.position
            && row.completed == self.session.binding.layers()
            && witness.known_next == expected_next
            && witness.streams.len() == self.session.binding.dims().hc_width()
            && witness.streams.iter().all(|v| v.is_finite())
    }
    pub(in crate::qwen_forward) fn validate_row<'a>(
        &self,
        witness: &'a ChunkRowResidual,
    ) -> Result<(TokenId, Position, Option<TokenId>, &'a [f32])> {
        self.check()?;
        self.check_witness(witness)?;
        let index = self.witness_index(witness)?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        if !self.witness_row_matches(witness, index, row) {
            return Err(Error::IdentityMismatch);
        }
        Ok((witness.token, witness.position, witness.known_next, witness.streams.as_ref()))
    }
    pub(in crate::qwen_forward) fn row_ids(&self, index: usize) -> Result<(TokenId, Position)> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        Ok((row.token, row.position))
    }
    pub(in crate::qwen_forward) fn len(&self) -> usize {
        self.rows.len()
    }

    /// A GDN chunk begins on an idle windowed transaction at row 0 of a GDN layer; returns the layer slot.
    fn gdn_begin_slot(&self, layer: LayerId) -> Result<usize> {
        let slot = layer.get() as usize;
        if !self.windowed
            || self.gdn_chunk.is_some()
            || self.micro.active.is_some()
            || self.next_layer != layer.get()
            || self.next_row != 0
            || self.micro.cursor != 0
            || slot >= self.session.binding.layers() as usize
            || !self.session.gdn_layers[slot]
            || self.rows.iter().any(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(slot)
    }
    /// The rolling GDN state at the first row: the retained prior, or the zero state at position 0.
    fn gdn_begin_prior(&self, slot: usize, layer: LayerId, first: Position) -> Result<GdnPrior> {
        let prior = match &self.next_gdn[slot] {
            Some(prior) => prior.clone(),
            None if first.get() == 0 => GdnPrior::zero(self.session.binding.clone(), &self.session.gdn_owner, layer)?,
            None => return Err(Error::IdentityMismatch),
        };
        prior.validate(&self.session.binding, &self.session.gdn_owner, layer, first)?;
        Ok(prior)
    }
    pub(in crate::qwen_forward) fn begin_gdn_chunk(&mut self, layer: LayerId) -> Result<GdnChunkStart> {
        self.check()?;
        let slot = self.gdn_begin_slot(layer)?;
        let first = self.rows.first().ok_or(Error::InvalidPosition)?.position;
        let prior = self.gdn_begin_prior(slot, layer, first)?;
        let start = GdnChunkStart(Rc::new(GdnChunkAnchor {
            binding: self.session.binding.clone(),
            chunk: self.chunk.clone(),
            prior,
            layer,
            first,
            end: self.end,
            count: self.rows.len(),
        }));
        start.validate_binding(&self.session.binding)?;
        self.gdn_chunk = Some(GdnChunkJournal { start: start.clone(), accepted: 0 });
        Ok(start)
    }
    /// Every row of the chunk completed the layer and no phase is in flight.
    fn gdn_finish_ready(&self, journal: &GdnChunkJournal, layer: LayerId) -> bool {
        Rc::ptr_eq(&self.chunk, &journal.start.0.chunk)
            && self.micro.active.is_none()
            && self.micro.cursor == 0
            && self.next_row == 0
            && self.next_layer == layer.get() + 1
            && journal.accepted == self.rows.len()
            && self.batch.layer.is_none()
            && self.attention.layer.is_none()
            && self.attention.authorized.is_none()
            && self.rows.iter().all(|row| row.completed == layer.get() + 1)
    }
    /// The seal of the journaled chunk once every row completed the layer; otherwise the transaction aborts.
    fn begin_gdn_finish(&mut self) -> Result<(GdnChunkSeal, LayerId)> {
        self.check()?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        let layer = journal.start.0.layer;
        if !self.gdn_finish_ready(journal, layer) {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        Ok((GdnChunkSeal { start: journal.start.clone() }, layer))
    }
    pub(in crate::qwen_forward) fn finish_gdn_chunk<'ctx>(
        &mut self,
        owner: super::super::super::super::gdn::chunk_device::GdnChunkDevice<'ctx>,
        binding: &ModelBinding,
        cache: &super::super::super::super::dense_weight_cache::DenseWeightCache<'ctx>,
    ) -> Result<()> {
        let (seal, layer) = self.begin_gdn_finish()?;
        // A verification finish keeps its state on the device; a plain finish yields the validated prior.
        let finished = if owner.is_verification() {
            owner.finish_verification(seal, binding, cache).map(|()| None)
        } else {
            owner.finish(seal, binding, cache).and_then(|prior| {
                let end = Position::new(self.end, self.session.binding.position_dimension())?;
                prior.validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
                Ok(Some(prior))
            })
        };
        self.settle_failure(&finished);
        if let Some(prior) = finished? {
            self.next_gdn[layer.get() as usize] = Some(prior);
        }
        self.gdn_chunk = None;
        Ok(())
    }
    // Ephemeral, private stage view: shares real binding/Context/state owners,
    // never publishes or mints a TargetStepOrigin. Its unused layer states
    // may have different positions; only the current causal layer is consumed.
    pub(in super::super) fn stage_view(&self, index: usize) -> Result<QwenSession<'driver>> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        Ok(QwenSession {
            binding: self.session.binding.clone(),
            owner: Rc::clone(&self.session.owner),
            owner_thread: self.session.owner_thread,
            predecessors: row.predecessors,
            next_position: row.position.get(),
            cuda: self.session.cuda.clone(),
            checkpoint_generation: self.session.checkpoint_generation,
            cuda_failed: false,
            layer_count: self.session.layer_count,
            ple_required: self.session.ple_required,
            ple_owner: self.session.ple_owner.clone(),
            ple_state: self.next_ple.clone(),
            gdn_layers: self.session.gdn_layers,
            gdn_owner: self.session.gdn_owner.clone(),
            gdn_states: self.next_gdn.clone(),
            qsa_layers: self.session.qsa_layers,
            qsa_owner: self.session.qsa_owner.clone(),
            qsa_states: self.next_qsa.clone(),
            state_lag: None,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            resident_qsa_states: self.session.resident_qsa_states.clone(),
        })
    }
}
