//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (5).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn read_attention_column(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<super::super::super::super::gr::DetachedGrRead>,
    ) -> Result<ChunkAttentionRow> {
        let (first, end) = self.phase_span()?;
        if layer.get() != self.next_layer
            || layer.get() >= 48
            || self.next_row != first
            || index < first
            || index >= end
            || self.batch_layer.is_some()
            || index != self.attention_next
            || self.attention_layer.is_some_and(|old| old != layer)
            || self
                .rows
                .get(index)
                .is_none_or(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        if self.attention_layer.is_none() {
            self.attention_sources
                .try_reserve_exact(self.rows.len())
                .map_err(|_| Error::InputAllocation)?;
            self.attention_sources.resize_with(self.rows.len(), || None);
            self.attention_layer = Some(layer);
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let position = row.position;
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|read| {
            read.ready()
                .validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
            read.ready()
                .identity()
                .validate(step.token(), position, layer)?;
            if layer.get() == 1 && self.session.ple_required {
                let next = step
                    .ple_pending
                    .take()
                    .ok_or(Error::Unsupported(Stage::Input))?
                    .into_prior();
                if next.next_position() != position.get() + 1 {
                    return Err(Error::IdentityMismatch);
                }
                self.next_ple = Some(next);
                self.record_verification_ple(index, position)?;
            } else if step.ple_pending.is_some() {
                return Err(Error::IdentityMismatch);
            }
            if step.gdn_pending.iter().any(Option::is_some)
                || step.qsa_pending.iter().any(Option::is_some)
            {
                return Err(Error::IdentityMismatch);
            }
            Ok(read)
        });
        match result {
            Ok(read) => {
                let proof = Rc::new(());
                let read = Rc::new(read);
                self.attention_sources[index] = Some(AttentionSource {
                    proof: Rc::clone(&proof),
                    read: Rc::clone(&read),
                });
                self.attention_next += 1;
                Ok(ChunkAttentionRow {
                    chunk: Rc::clone(&self.chunk),
                    proof,
                    index,
                    layer,
                    read,
                    window: self.window_proof(),
                })
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    pub(in crate::qwen_forward) fn validate_attention_input(
        &self,
        index: usize,
        layer: LayerId,
        ready: &super::super::super::super::gr::ResidualReady,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        if index < first
            || index >= end
            || self.attention_layer != Some(layer)
            || self.attention_next != end
        {
            return Err(Error::IdentityMismatch);
        }
        let source = self
            .attention_sources
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(Error::IdentityMismatch)?;
        if !std::ptr::eq(source.read.ready(), ready) {
            return Err(Error::IdentityMismatch);
        }
        ready.validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
        let (token, position) = self.row_ids(index)?;
        ready.identity().validate(token, position, layer)
    }
    pub(in crate::qwen_forward) fn validate_attention_column(
        &self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
    ) -> Result<()> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn prepare_attention_layer_batch<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::super::super::gr::DetachedGrRead,
        ) -> Result<T>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
            || self.attention_authorized.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        self.attention_authorized = Some(index);
        let result = self.prepare_layer_batch(index, layer, |step| execute(step, &read.read));
        self.attention_authorized = None;
        if result.is_ok() {
            self.attention_sources[index] = None;
        }
        result
    }
    pub(in crate::qwen_forward) fn prepare_attention_ffn(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::super::super::gr::DetachedGrRead,
        ) -> Result<super::super::super::super::moe_expert::PreparedMoeRow>,
    ) -> Result<ChunkFfnRow> {
        let (row, proof) = self.prepare_attention_layer_batch(index, layer, read, execute)?;
        row.validate(
            &self.session.binding,
            self.rows[index].token,
            self.rows[index].position,
            layer,
        )?;
        Ok(ChunkFfnRow { proof, row })
    }
    pub(in crate::qwen_forward) fn prepare_attention_ffn_device_gdn(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::super::super::gr::DetachedGrRead,
            GdnChunkRow,
        ) -> Result<(
            super::super::super::super::moe_expert::PreparedMoeRow,
            super::super::super::super::gdn::chunk_device::ChunkEdge,
        )>,
    ) -> Result<ChunkFfnRow> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index]
            .as_ref()
            .ok_or(Error::IdentityMismatch)?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &read.chunk)
            || !Rc::ptr_eq(&source.proof, &read.proof)
            || !Rc::ptr_eq(&source.read, &read.read)
            || read.index != index
            || read.layer != layer
            || self.attention_authorized.is_some()
            || journal.accepted != index
        {
            return Err(Error::IdentityMismatch);
        }
        let actual = &self.rows[index];
        let row = GdnChunkRow {
            start: journal.start.clone(),
            index,
            identity: TokenLayer::new(actual.token, actual.position, layer),
            proof: source.proof.clone(),
            window: read.window.clone(),
            key: Rc::new(()),
        };
        row.validate(&journal.start, index, &self.session.binding)?;
        self.attention_authorized = Some(index);
        let result = self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step, &read.read, row).map(|(v, e)| (v, Some(e)))
        });
        self.attention_authorized = None;
        let (row, proof) = result?;
        self.attention_sources[index] = None;
        row.validate(
            &self.session.binding,
            self.rows[index].token,
            self.rows[index].position,
            layer,
        )?;
        Ok(ChunkFfnRow { proof, row })
    }
}
