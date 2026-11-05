//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (3).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prompt_qsa_prior(
        &self, layer: LayerId, prior: &QsaIndexPrior,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get() || self.next_row != first
            || self.attention_layer != Some(layer) || self.attention_next != end
            || self.batch_layer.is_some() || self.attention_authorized.is_some()
            || self.next_qsa[slot].as_ref().is_none_or(|actual| !actual.same_state(prior))
        { return Err(Error::IdentityMismatch); }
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
        execute: impl FnOnce(
            &mut QwenSession<'driver>,
            Position,
            TokenId,
            &[f32],
            TargetStepOrigin,
        ) -> Result<()>,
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
    pub(in crate::qwen_forward) fn validate_row<'a>(
        &self,
        witness: &'a ChunkRowResidual,
    ) -> Result<(TokenId, Position, Option<TokenId>, &'a [f32])> {
        self.check()?;
        if self.gdn_chunk.is_some()
            || !self.finished
            || !witness.binding.matches(&self.session.binding)
            || !Rc::ptr_eq(&witness.chunk, &self.chunk)
            || !witness.origin.same_prefix(&self.origin)
        {
            return Err(Error::IdentityMismatch);
        }
        witness.origin.validate(self.session)?;
        let index = usize::try_from(
            witness
                .position
                .get()
                .checked_sub(self.session.next_position)
                .ok_or(Error::InvalidPosition)?,
        )
        .map_err(|_| Error::Overflow)?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        let expected_next = self
            .rows
            .get(index + 1)
            .map(|r| r.token)
            .or(self.known_next);
        if row.token != witness.token
            || row.position != witness.position
            || row.completed != 48
            || witness.known_next != expected_next
            || witness.streams.len() != 10240
            || witness.streams.iter().any(|v| !v.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((
            witness.token,
            witness.position,
            witness.known_next,
            witness.streams.as_ref(),
        ))
    }
    pub(in crate::qwen_forward) fn row_ids(&self, index: usize) -> Result<(TokenId, Position)> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::InvalidPosition)?;
        Ok((row.token, row.position))
    }
    pub(in crate::qwen_forward) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(in crate::qwen_forward) fn begin_gdn_chunk(
        &mut self,
        layer: LayerId,
    ) -> Result<GdnChunkStart> {
        self.check()?;
        let slot = layer.get() as usize;
        if !self.windowed
            || self.gdn_chunk.is_some()
            || self.active_micro.is_some()
            || self.next_layer != layer.get()
            || self.next_row != 0
            || self.micro_cursor != 0
            || slot >= 48
            || !self.session.gdn_layers[slot]
            || self.rows.iter().any(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let first = self.rows.first().ok_or(Error::InvalidPosition)?.position;
        let prior = match &self.next_gdn[slot] {
            Some(prior) => prior.clone(),
            None if first.get() == 0 => {
                GdnPrior::zero(self.session.binding.clone(), &self.session.gdn_owner, layer)?
            }
            None => return Err(Error::IdentityMismatch),
        };
        prior.validate(&self.session.binding, &self.session.gdn_owner, layer, first)?;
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
        self.gdn_chunk = Some(GdnChunkJournal {
            start: start.clone(),
            accepted: 0,
        });
        Ok(start)
    }
    pub(in crate::qwen_forward) fn finish_gdn_chunk<'ctx>(
        &mut self,
        owner: super::super::super::super::gdn::chunk_device::GdnChunkDevice<'ctx>,
        binding: &ModelBinding,
        cache: &super::super::super::super::dense_weight_cache::DenseWeightCache<'ctx>,
    ) -> Result<()> {
        self.check()?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        let layer = journal.start.0.layer;
        if !Rc::ptr_eq(&self.chunk, &journal.start.0.chunk)
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || self.next_row != 0
            || self.next_layer != layer.get() + 1
            || journal.accepted != self.rows.len()
            || self.batch_layer.is_some()
            || self.attention_layer.is_some()
            || self.attention_authorized.is_some()
            || self.rows.iter().any(|row| row.completed != layer.get() + 1)
        {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        let seal = GdnChunkSeal {
            start: journal.start.clone(),
        };
        if owner.is_verification() {
            let result=owner.finish_verification(seal,binding,cache);
            if let Err(error)=&result{self.session.note_mtp_failure(error);self.aborted=true;}
            result?;self.gdn_chunk=None;return Ok(());
        }
        let result = owner.finish(seal, binding, cache).and_then(|prior| {
            prior.validate(
                &self.session.binding,
                &self.session.gdn_owner,
                layer,
                Position::new(self.end, crate::qwen_forward::contract::position_dimension())?,
            )?;
            Ok(prior)
        });
        match result {
            Ok(prior) => {
                self.next_gdn[layer.get() as usize] = Some(prior);
                self.gdn_chunk = None;
                Ok(())
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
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
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            resident_qsa_states:self.session.resident_qsa_states.clone(),
        })
    }
}
