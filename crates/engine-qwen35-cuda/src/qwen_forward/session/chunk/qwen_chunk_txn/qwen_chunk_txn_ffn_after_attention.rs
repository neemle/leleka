//! The FFN step after an attention row: validates the row's batch proof, rolls the pending PLE, GDN and QSA history
//! into the next priors (or the device GDN edge) and prepares the FFN injection.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::super::super::{gr::DetachedGrRead, moe_expert::PreparedMoeRow};
use super::{
    ChunkFfnRow, Error, FfnInjectionRow, GdnChunkRow, GrRole, LayerId, ModelBinding, Position, PreparedLayerRow,
    QwenChunkTxn, QwenStepTxn, Rc, Result, Stage, TokenLayer,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn ffn_after_attention_step(
        &self,
        proof: PreparedLayerRow,
        read: DetachedGrRead,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, DetachedGrRead) -> Result<PreparedMoeRow>,
    ) -> Result<ChunkFfnRow> {
        let actual = &self.rows[proof.index];
        let (token, position) = (actual.token, actual.position);
        let mut view = self.stage_view(proof.index)?;
        let mut step = view.begin(token, position)?;
        step.input = Some(actual.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = actual.completed;
        let row = execute(&mut step, read)?;
        if step.ple_pending.is_some()
            || step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
        {
            return Err(Error::IdentityMismatch);
        }
        row.validate(&self.session.binding, token, position, proof.layer)?;
        Ok(ChunkFfnRow { proof, row })
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_ffn_after_attention(
        &mut self,
        proof: PreparedLayerRow,
        read: DetachedGrRead,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, DetachedGrRead) -> Result<PreparedMoeRow>,
    ) -> Result<ChunkFfnRow> {
        let span = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        self.check_prepared_row(&proof, span)?;
        let actual = &self.rows[proof.index];
        if actual.completed != proof.layer.get() {
            return Err(Error::IdentityMismatch);
        }
        read.ready().validate_origin(&self.session.binding, GrRole::Ffn(proof.layer.get()))?;
        read.ready().identity().validate(actual.token, actual.position, proof.layer)?;
        let result = self.ffn_after_attention_step(proof, read, execute);
        self.settle_failure(&result);
        result
    }
    /// The step holds no pending history and the row is the one authorized for this device GDN edge.
    fn check_edge_step(&self, step: &QwenStepTxn<'_, 'driver>, index: usize) -> Result<()> {
        if step.ple_pending.is_some()
            || step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
            || self.attention.authorized != Some(index)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The edge row is the journal's next row and the live source of `index`.
    fn check_edge_row(&self, row: &GdnChunkRow, index: usize, layer: LayerId) -> Result<()> {
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        row.validate(&journal.start, journal.accepted, &self.session.binding)?;
        let actual = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let source = self.attention.sources.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)?;
        if row.index != index
            || row.identity != TokenLayer::new(actual.token, actual.position, layer)
            || !Rc::ptr_eq(&source.proof, &row.proof)
            || !Rc::ptr_eq(&self.chunk, &row.start.0.chunk)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn roll_device_gdn(
        &mut self,
        step: &QwenStepTxn<'_, 'driver>,
        index: usize,
        layer: LayerId,
        edge: super::super::super::super::gdn::chunk_device::ChunkEdge,
    ) -> Result<()> {
        self.check_edge_step(step, index)?;
        let (row, verified) = edge.into_parts();
        self.validate_window_proof(&row.window)?;
        self.check_edge_row(&row, index, layer)?;
        if let Some(proof) = verified {
            self.record_device_gdn(index, layer, proof)?;
        } else if self.device_gdn_lease()?.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.gdn_chunk.as_mut().ok_or(Error::IdentityMismatch)?.accepted += 1;
        Ok(())
    }
    /// The proof does not name the batch row stored for `index` at `layer`, or the window cursors are off.
    fn ffn_row_mismatch(
        &self,
        (first, end): (usize, usize),
        (index, layer): (usize, LayerId),
        row: &ChunkFfnRow,
        stored: &Rc<()>,
    ) -> bool {
        let proof = &row.proof;
        self.batch.layer != Some(layer)
            || index < first
            || index >= end
            || self.next_row != end
            || self.batch.completed != first
            || proof.index != index
            || proof.layer != layer
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || !Rc::ptr_eq(stored, &proof.proof)
    }
    pub(in crate::qwen_forward) fn validate_ffn_row(
        &self,
        index: usize,
        layer: LayerId,
        row: &ChunkFfnRow,
    ) -> Result<()> {
        let span = self.phase_span()?;
        self.validate_window_proof(&row.proof.window)?;
        let stored = self.batch.rows.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)?;
        if self.ffn_row_mismatch(span, (index, layer), row, stored) {
            return Err(Error::IdentityMismatch);
        }
        let (token, position) = self.row_ids(index)?;
        row.row.validate(&self.session.binding, token, position, layer)
    }
    pub(in crate::qwen_forward) fn prepare_ffn_injection(
        &mut self,
        index: usize,
        layer: LayerId,
        binding: &ModelBinding,
        injection: FfnInjectionRow,
    ) -> Result<(super::super::super::super::gr::GrBatchRow, PreparedLayerRow)> {
        let FfnInjectionRow { row, expert } = injection;
        self.validate_ffn_row(index, layer, &row)?;
        expert.validate_origin(&self.session.binding)?;
        let (token, position) = self.row_ids(index)?;
        expert.identity().validate(token, position, layer)?;
        let mut view = self.stage_view(index)?;
        let mut step = view.begin(token, position)?;
        step.input = Some(self.rows[index].input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = self.rows[index].completed;
        let result = super::super::super::super::gr::GrStage::prepare_detached_batch_injection(
            binding,
            row.row.into_read(),
            expert.output(),
            expert.identity(),
            &mut step,
        );
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        Ok((result?, row.proof))
    }
    /// A source-owned attention row holds no PLE history of its own.
    fn check_source_owned_ple(&self, step: &QwenStepTxn<'_, 'driver>) -> Result<()> {
        let index = self.attention.authorized.ok_or(Error::IdentityMismatch)?;
        if self.attention.sources.get(index).and_then(Option::as_ref).is_none() || step.ple_pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Layer one releases the pending PLE state into the rolling prior.
    fn roll_ple_layer_one(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        (position, next_position): (Position, u64),
    ) -> Result<()> {
        let next = step.ple_pending.take().ok_or(Error::Unsupported(Stage::Input))?.into_prior();
        if next.next_position() != next_position {
            return Err(Error::IdentityMismatch);
        }
        self.next_ple = Some(next);
        self.record_verification_ple(self.next_row, position)
    }
    /// Validate the PLE history of the step: a source-owned row holds none, other rows admit it at layer one only.
    fn roll_pending_ple(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        layer: LayerId,
        (position, next_position): (Position, u64),
    ) -> Result<()> {
        if self.attention.layer == Some(layer) {
            self.check_source_owned_ple(step)?;
        } else if layer.get() == 1 && self.session.ple_required {
            self.roll_ple_layer_one(step, (position, next_position))?;
        } else if step.ple_pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Release the pending rolling state of the current causal layer (GDN or QSA) into the next priors.
    fn roll_pending_layer(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        layer: LayerId,
        next_position: u64,
    ) -> Result<()> {
        let slot = layer.get() as usize;
        if self.session.gdn_layers[slot] {
            let next = step.gdn_pending[slot].take().ok_or(Error::Unsupported(Stage::Gdn))?.into_prior();
            if next.layer() != layer || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            self.next_gdn[slot] = Some(next);
        } else if self.session.qsa_layers[slot] {
            let next = step.qsa_pending[slot].take().ok_or(Error::Unsupported(Stage::QsaIndex))?.into_prior();
            if next.layer() != layer || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            self.next_qsa[slot] = Some(next);
        } else {
            return Err(Error::InvalidLayer);
        }
        Ok(())
    }
    pub(in super::super) fn roll_actual_pending(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        // Validate pending producers now, then release each previous rolling
        // state before another row executes this causal layer.
        let next_position = position.get().checked_add(1).ok_or(Error::Overflow)?;
        self.roll_pending_ple(step, layer, (position, next_position))?;
        self.roll_pending_layer(step, layer, next_position)?;
        self.record_verification_prior(self.next_row, layer, position)?;
        // No hidden noncurrent-layer candidate is admitted.
        if step.gdn_pending.iter().any(Option::is_some) || step.qsa_pending.iter().any(Option::is_some) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
