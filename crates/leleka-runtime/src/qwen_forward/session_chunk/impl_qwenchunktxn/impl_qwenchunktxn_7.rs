//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (7).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_ffn_after_attention(
        &mut self,
        proof: PreparedLayerRow,
        read: super::super::super::super::gr::DetachedGrRead,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            super::super::super::super::gr::DetachedGrRead,
        ) -> Result<super::super::super::super::moe_expert::PreparedMoeRow>,
    ) -> Result<ChunkFfnRow> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first
            || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || self.next_layer != proof.layer.get()
            || self.next_row != end
            || self.batch_completed != first
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self.batch_rows.get(proof.index).and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
        let actual = &self.rows[proof.index];
        let token = actual.token;
        let position = actual.position;
        if actual.completed != proof.layer.get() {
            return Err(Error::IdentityMismatch);
        }
        read.ready().validate_origin(&self.session.binding, GrRole::Ffn(proof.layer.get()))?;
        read.ready().identity().validate(token, position, proof.layer)?;
        let result = (|| {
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
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    pub(in super::super) fn roll_device_gdn(
        &mut self,
        step: &QwenStepTxn<'_, 'driver>,
        index: usize,
        layer: LayerId,
        edge: super::super::super::super::gdn::chunk_device::ChunkEdge,
    ) -> Result<()> {
        if step.ple_pending.is_some()
            || step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
            || self.attention_authorized != Some(index)
        {
            return Err(Error::IdentityMismatch);
        }
        let (row,verified) = edge.into_parts();
        self.validate_window_proof(&row.window)?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        row.validate(&journal.start, journal.accepted, &self.session.binding)?;
        let actual = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let source = self
            .attention_sources
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if row.index != index
            || row.identity != TokenLayer::new(actual.token, actual.position, layer)
            || !Rc::ptr_eq(&source.proof, &row.proof)
            || !Rc::ptr_eq(&self.chunk, &row.start.0.chunk)
        {
            return Err(Error::IdentityMismatch);
        }
        if let Some(proof)=verified {self.record_device_gdn(index,layer,proof)?;}
        else if self.device_gdn_lease()?.is_some(){return Err(Error::IdentityMismatch);}
        self.gdn_chunk
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .accepted += 1;
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate_ffn_row(
        &self,
        index: usize,
        layer: LayerId,
        row: &ChunkFfnRow,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        let proof = &row.proof;
        self.validate_window_proof(&proof.window)?;
        let stored = self
            .batch_rows
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if self.batch_layer != Some(layer)
            || index < first
            || index >= end
            || self.next_row != end
            || self.batch_completed != first
            || proof.index != index
            || proof.layer != layer
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || !Rc::ptr_eq(stored, &proof.proof)
        {
            return Err(Error::IdentityMismatch);
        }
        let (token, position) = self.row_ids(index)?;
        row.row
            .validate(&self.session.binding, token, position, layer)
    }
    pub(in crate::qwen_forward) fn prepare_ffn_injection(
        &mut self,
        index: usize,
        layer: LayerId,
        row: ChunkFfnRow,
        binding: &ModelBinding,
        expert: super::super::super::super::moe_expert::ExpertReady,
    ) -> Result<(super::super::super::super::gr::GrBatchRow, PreparedLayerRow)> {
        self.validate_ffn_row(index, layer, &row)?;
        expert.validate_origin(&self.session.binding)?;
        let (token, position) = self.row_ids(index)?;
        expert.identity().validate(token, position, layer)?;
        let mut view = self.stage_view(index)?;
        let mut step = view.begin(token, position)?;
        step.input = Some(
            self.rows[index]
                .input
                .clone()
                .ok_or(Error::Unsupported(Stage::Input))?,
        );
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
    pub(in super::super) fn roll_actual_pending(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        // Validate pending producers now, then release each previous rolling
        // state before another row executes this causal layer.
        let slot = layer.get() as usize;
        let next_position = position.get().checked_add(1).ok_or(Error::Overflow)?;
        if self.attention_layer == Some(layer) {
            let index = self.attention_authorized.ok_or(Error::IdentityMismatch)?;
            if self
                .attention_sources
                .get(index)
                .and_then(Option::as_ref)
                .is_none()
                || step.ple_pending.is_some()
            {
                return Err(Error::IdentityMismatch);
            }
        } else {
            if layer.get() == 1 && self.session.ple_required {
                let next = step
                    .ple_pending
                    .take()
                    .ok_or(Error::Unsupported(Stage::Input))?
                    .into_prior();
                if next.next_position() != next_position {
                    return Err(Error::IdentityMismatch);
                }
                self.next_ple = Some(next);
                self.record_verification_ple(self.next_row, position)?;
            } else if step.ple_pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        if self.session.gdn_layers[slot] {
            let next = step.gdn_pending[slot]
                .take()
                .ok_or(Error::Unsupported(Stage::Gdn))?
                .into_prior();
            if next.layer() != layer || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            self.next_gdn[slot] = Some(next);
        } else if self.session.qsa_layers[slot] {
            let next = step.qsa_pending[slot]
                .take()
                .ok_or(Error::Unsupported(Stage::QsaIndex))?
                .into_prior();
            if next.layer() != layer || next.next_position() != next_position {
                return Err(Error::IdentityMismatch);
            }
            self.next_qsa[slot] = Some(next);
        } else {
            return Err(Error::InvalidLayer);
        }
        self.record_verification_prior(self.next_row, layer, position)?;
        // No hidden noncurrent-layer candidate is admitted.
        if step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
