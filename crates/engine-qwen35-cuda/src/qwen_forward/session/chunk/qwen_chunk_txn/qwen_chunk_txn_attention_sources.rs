//! Attention reads of a chunk layer: opens the per-row source slots, admits layer-one PLE history, mints the row
//! capability of each completed read and prepares the batch and FFN steps (host and device GDN) that consume it.

use super::super::super::super::gr::DetachedGrRead;
use super::{
    AttentionSource, ChunkAttentionRow, ChunkFfnRow, Error, GdnChunkRow, GrRole, LayerId, Position, PreparedLayerRow,
    QwenChunkTxn, QwenStepTxn, Rc, Result, Stage, TokenLayer,
};

/// The prepared MoE row and chunk edge of a device-GDN attention FFN.
type DeviceGdnFfn =
    (super::super::super::super::moe_expert::PreparedMoeRow, super::super::super::super::gdn::chunk_device::ChunkEdge);

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// The column is the next causal row of `layer` inside the active phase.
    fn check_attention_column(&self, index: usize, layer: LayerId, (first, end): (usize, usize)) -> Result<()> {
        if layer.get() != self.next_layer
            || layer.get() >= self.session.binding.layers()
            || self.next_row != first
            || index < first
            || index >= end
            || self.batch.layer.is_some()
            || index != self.attention.next
            || self.attention.layer.is_some_and(|old| old != layer)
            || self.rows.get(index).is_none_or(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Allocate the per-row source slots on the first read of the layer.
    pub(super) fn open_attention_sources(&mut self, layer: LayerId) -> Result<()> {
        if self.attention.layer.is_none() {
            self.attention.sources.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
            self.attention.sources.resize_with(self.rows.len(), || None);
            self.attention.layer = Some(layer);
        }
        Ok(())
    }
    /// PLE history is admitted at layer one only, and no GDN or QSA history may be pending yet.
    pub(super) fn admit_row_ple(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        layer: LayerId,
        (index, position): (usize, Position),
    ) -> Result<()> {
        if layer.get() == 1 && self.session.ple_required {
            let next = step.ple_pending.take().ok_or(Error::Unsupported(Stage::Input))?.into_prior();
            if next.next_position() != position.get() + 1 {
                return Err(Error::IdentityMismatch);
            }
            self.next_ple = Some(next);
            self.record_verification_ple(index, position)?;
        } else if step.ple_pending.is_some() {
            return Err(Error::IdentityMismatch);
        }
        if step.gdn_pending.iter().any(Option::is_some) || step.qsa_pending.iter().any(Option::is_some) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Mint the row capability for a completed read and record its source.
    pub(super) fn publish_attention_source(
        &mut self,
        layer: LayerId,
        index: usize,
        read: DetachedGrRead,
    ) -> ChunkAttentionRow {
        let proof = Rc::new(());
        let read = Rc::new(read);
        self.attention.sources[index] = Some(AttentionSource { proof: Rc::clone(&proof), read: Rc::clone(&read) });
        ChunkAttentionRow { chunk: Rc::clone(&self.chunk), proof, index, layer, read, window: self.window_proof() }
    }
    pub(in crate::qwen_forward) fn read_attention_column(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<DetachedGrRead>,
    ) -> Result<ChunkAttentionRow> {
        self.check_attention_column(index, layer, self.phase_span()?)?;
        self.open_attention_sources(layer)?;
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let position = row.position;
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|read| {
            read.ready().validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
            read.ready().identity().validate(step.token(), position, layer)?;
            self.admit_row_ple(&mut step, layer, (index, position))?;
            Ok(read)
        });
        let result = result.map(|read| {
            let row = self.publish_attention_source(layer, index, read);
            self.attention.next += 1;
            row
        });
        self.settle_failure(&result);
        result
    }
    pub(in crate::qwen_forward) fn validate_attention_input(
        &self,
        index: usize,
        layer: LayerId,
        ready: &super::super::super::super::gr::ResidualReady,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        if index < first || index >= end || self.attention.layer != Some(layer) || self.attention.next != end {
            return Err(Error::IdentityMismatch);
        }
        let source = self.attention.sources.get(index).and_then(Option::as_ref).ok_or(Error::IdentityMismatch)?;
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
        let source = self.attention.sources[index].as_ref().ok_or(Error::IdentityMismatch)?;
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
    /// The read is the one recorded for `index` in this chunk at `layer`.
    fn read_is_source(
        &self,
        source: &AttentionSource,
        read: &ChunkAttentionRow,
        (index, layer): (usize, LayerId),
    ) -> bool {
        Rc::ptr_eq(&self.chunk, &read.chunk)
            && Rc::ptr_eq(&source.proof, &read.proof)
            && Rc::ptr_eq(&source.read, &read.read)
            && read.index == index
            && read.layer == layer
    }
    pub(in crate::qwen_forward) fn prepare_attention_layer_batch<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead) -> Result<T>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention.sources[index].as_ref().ok_or(Error::IdentityMismatch)?;
        if !self.read_is_source(source, read, (index, layer)) || self.attention.authorized.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.attention.authorized = Some(index);
        let result = self.prepare_layer_batch(index, layer, |step| execute(step, &read.read));
        self.attention.authorized = None;
        if result.is_ok() {
            self.attention.sources[index] = None;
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
        row.validate(&self.session.binding, self.rows[index].token, self.rows[index].position, layer)?;
        Ok(ChunkFfnRow { proof, row })
    }
    /// The read is the live source of `index` and the GDN journal stands at that row: mint its chunk row.
    pub(super) fn gdn_ffn_row(&self, index: usize, layer: LayerId, read: &ChunkAttentionRow) -> Result<GdnChunkRow> {
        let source = self.attention.sources[index].as_ref().ok_or(Error::IdentityMismatch)?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if !self.read_is_source(source, read, (index, layer))
            || self.attention.authorized.is_some()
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
        Ok(row)
    }
    pub(in crate::qwen_forward) fn prepare_attention_ffn_device_gdn(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead, GdnChunkRow) -> Result<DeviceGdnFfn>,
    ) -> Result<ChunkFfnRow> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let row = self.gdn_ffn_row(index, layer, read)?;
        self.attention.authorized = Some(index);
        let result = self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step, &read.read, row).map(|(v, e)| (v, Some(e)))
        });
        self.attention.authorized = None;
        let (row, proof) = result?;
        self.attention.sources[index] = None;
        row.validate(&self.session.binding, self.rows[index].token, self.rows[index].position, layer)?;
        Ok(ChunkFfnRow { proof, row })
    }
}
