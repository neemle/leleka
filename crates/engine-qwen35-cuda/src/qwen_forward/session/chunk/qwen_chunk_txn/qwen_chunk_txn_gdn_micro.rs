//! GDN micro windows of a prefill layer: the whole prompt GDN window completes before any row edge advances, then its
//! per-row products enter the journal; also the check and enlisting of prepared attention-output rows against their
//! causal proofs.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::super::super::{gdn::chunk_device::ChunkEdge, gr::DetachedGrRead};
use super::{
    ChunkAttentionRow, Context, Error, GdnChunkMicro, GdnChunkRow, GdnChunkStart, GrRole, LayerId, PreparedLayerRow,
    QwenChunkTxn, QwenStepTxn, Rc, Result, Stage, TokenLayer,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// The device attention edge is genuine, but independent FFN GR reads may
    /// be completed after collecting all causal attention rows of this window.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_device_gdn<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead, GdnChunkRow) -> Result<(T, ChunkEdge)>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let row = self.gdn_ffn_row(index, layer, read)?;
        self.attention.authorized = Some(index);
        let result = self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step, &read.read, row).map(|(value, edge)| (value, Some(edge)))
        });
        self.attention.authorized = None;
        if result.is_ok() {
            self.attention.sources[index] = None;
        }
        result
    }

    /// The cursors stand at the window's first row of `layer` with the attention reads complete and no phase open.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn gdn_micro_cursors_off(&self, layer: LayerId, (first, end): (usize, usize), accepted: usize) -> bool {
        self.next_layer != layer.get()
            || self.next_row != first
            || self.attention.next != end
            || self.batch.layer.is_some()
            || self.attention.layer != Some(layer)
            || self.attention.authorized.is_some()
            || accepted != first
    }
    /// The GDN journal stands at the window's first row, the attention reads of the window are complete and
    /// no device lease or phase is in flight: returns the chunk start.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn gdn_micro_start(&self, layer: LayerId, (first, end): (usize, usize), count: usize) -> Result<GdnChunkStart> {
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if self.device_gdn_lease()?.is_some()
            || self.gdn_micro_cursors_off(layer, (first, end), journal.accepted)
            || count != end - first
            || !(1..=64).contains(&count)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(journal.start.clone())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn build_gdn_micro(
        &self,
        start: GdnChunkStart,
        layer: LayerId,
        first: usize,
        attention: &[ChunkAttentionRow],
    ) -> Result<GdnChunkMicro> {
        let mut micro = GdnChunkMicro { start, first, rows: Vec::new(), reads: Vec::new() };
        micro.rows.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
        micro.reads.try_reserve_exact(attention.len()).map_err(|_| Error::InputAllocation)?;
        for (local, read) in attention.iter().enumerate() {
            let index = first + local;
            self.validate_attention_column(index, layer, read)?;
            let actual = &self.rows[index];
            micro.rows.push(GdnChunkRow {
                start: micro.start.clone(),
                index,
                identity: TokenLayer::new(actual.token, actual.position, layer),
                proof: Rc::clone(&read.proof),
                window: read.window.clone(),
                key: Rc::new(()),
            });
            micro.reads.push(Rc::clone(&read.read));
        }
        micro.validate(&micro.start, first, &self.session.binding)?;
        Ok(micro)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn consume_gdn_micro_row<T, R>(
        &mut self,
        layer: LayerId,
        (local, index): (usize, usize),
        (read, product): (&ChunkAttentionRow, R),
        consume: &mut impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>, &DetachedGrRead, R) -> Result<(T, ChunkEdge)>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_column(index, layer, read)?;
        if self.gdn_chunk.as_ref().is_none_or(|journal| journal.accepted != index) {
            return Err(Error::IdentityMismatch);
        }
        self.attention.authorized = Some(index);
        let prepared = self.prepare_layer_batch_internal(index, layer, |step| {
            consume(local, step, &read.read, product).map(|(value, edge)| (value, Some(edge)))
        });
        self.attention.authorized = None;
        let prepared = prepared?;
        self.attention.sources[index] = None;
        Ok(prepared)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn run_gdn_micro<T, R>(
        &mut self,
        layer: LayerId,
        attention: &[ChunkAttentionRow],
        (micro, execute): (&GdnChunkMicro, impl FnOnce(&GdnChunkMicro, &Context<'driver>) -> Result<Vec<R>>),
        mut consume: impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>, &DetachedGrRead, R) -> Result<(T, ChunkEdge)>,
    ) -> Result<Vec<(T, PreparedLayerRow)>> {
        let products = execute(micro, self.session.mtp_context()?)?;
        if products.len() != attention.len() {
            return Err(Error::IdentityMismatch);
        }
        let mut completed = Vec::new();
        completed.try_reserve_exact(products.len()).map_err(|_| Error::InputAllocation)?;
        for (local, (read, product)) in attention.iter().zip(products).enumerate() {
            let index = micro.first + local;
            completed.push(self.consume_gdn_micro_row(layer, (local, index), (read, product), &mut consume)?);
        }
        Ok(completed)
    }
    /// Complete the actual whole prompt GDN window before advancing any row
    /// edge. Only genuine per-row products/edges of that completed batch may
    /// then enter the ordinary current-transaction journal and GR producer.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_micro_gdn<T, R>(
        &mut self,
        layer: LayerId,
        attention: &[ChunkAttentionRow],
        execute: impl FnOnce(&GdnChunkMicro, &Context<'driver>) -> Result<Vec<R>>,
        consume: impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>, &DetachedGrRead, R) -> Result<(T, ChunkEdge)>,
    ) -> Result<Vec<(T, PreparedLayerRow)>> {
        let (first, end) = self.phase_span()?;
        let start = self.gdn_micro_start(layer, (first, end), attention.len())?;
        let micro = self.build_gdn_micro(start, layer, first, attention)?;
        let result = self.run_gdn_micro(layer, attention, (&micro, execute), consume);
        self.settle_failure(&result);
        result
    }

    /// The prepared row is the live Out batch row of the window: same chunk, layer, window and stored proof.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn check_prepared_row(&self, proof: &PreparedLayerRow, (first, end): (usize, usize)) -> Result<()> {
        if proof.index < first
            || proof.index >= end
            || self.batch.layer != Some(proof.layer)
            || self.next_layer != proof.layer.get()
            || self.next_row != end
            || self.batch.completed != first
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self
                .batch
                .rows
                .get(proof.index)
                .and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Validate a completed causal row against the actual read it registered.
    /// The source has already left attention_sources, so the unique live
    /// prepared-row proof carries its original Rc into the later Out batch.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prepared_attention_input(
        &self,
        proof: &PreparedLayerRow,
        input: &super::super::super::super::gr::ResidualReady,
    ) -> Result<()> {
        let span = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        self.check_prepared_row(proof, span)?;
        let source = proof.attention_source.as_ref().ok_or(Error::IdentityMismatch)?;
        if !std::ptr::eq(source.ready(), input) {
            return Err(Error::IdentityMismatch);
        }
        let actual = self.rows.get(proof.index).ok_or(Error::IdentityMismatch)?;
        if actual.completed != proof.layer.get() {
            return Err(Error::IdentityMismatch);
        }
        input.validate_origin(&self.session.binding, GrRole::Attention(proof.layer.get()))?;
        input.identity().validate(actual.token, actual.position, proof.layer)
    }

    /// The Out source is the one the prepared row registered, in this chunk and layer.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_output_source(&self, proof: &PreparedLayerRow, source: &ChunkAttentionRow) -> Result<()> {
        if source.index != proof.index
            || source.layer != proof.layer
            || !Rc::ptr_eq(&self.chunk, &source.chunk)
            || proof.attention_source.as_ref().is_none_or(|actual| !Rc::ptr_eq(actual, &source.read))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn run_output_step<T>(
        &self,
        index: usize,
        source: &ChunkAttentionRow,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead) -> Result<T>,
    ) -> Result<T> {
        let actual = &self.rows[index];
        let mut view = self.stage_view(index)?;
        let mut step = view.begin(actual.token, actual.position)?;
        step.input = Some(actual.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = actual.completed;
        let output = execute(&mut step, &source.read)?;
        if step.ple_pending.is_some()
            || step.gdn_pending.iter().any(Option::is_some)
            || step.qsa_pending.iter().any(Option::is_some)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(output)
    }
    /// Enlist a fully completed Out row into GR using its real causal proof
    /// and current transaction, without advancing attention a second time.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_output_after_causal<T>(
        &mut self,
        proof: &PreparedLayerRow,
        source: &ChunkAttentionRow,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &DetachedGrRead) -> Result<T>,
    ) -> Result<T> {
        self.validate_prepared_attention_input(proof, source.ready())?;
        self.validate_window_proof(&source.window)?;
        self.check_output_source(proof, source)?;
        let result = self.run_output_step(proof.index, source, execute);
        self.settle_failure(&result);
        result
    }

    /// Consume the actual prepared attention proof and completed FFN read;
    /// reopening a row for routing cannot advance its causal attention twice.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prepared_ffn_read(
        &self,
        proof: &PreparedLayerRow,
        read: &DetachedGrRead,
    ) -> Result<super::super::super::super::contract::TokenLayer> {
        let span = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        self.check_prepared_row(proof, span)?;
        let actual = &self.rows[proof.index];
        if actual.completed != proof.layer.get() {
            return Err(Error::IdentityMismatch);
        }
        read.ready().validate_origin(&self.session.binding, GrRole::Ffn(proof.layer.get()))?;
        let identity = read.ready().identity();
        identity.validate(actual.token, actual.position, proof.layer)?;
        Ok(identity)
    }
}
