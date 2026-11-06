//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (6).

#[allow(unused_imports)]
use super::*;

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// The device attention edge is genuine, but independent FFN GR reads may
    /// be completed after collecting all causal attention rows of this window.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_device_gdn<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        read: &ChunkAttentionRow,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::super::super::gr::DetachedGrRead,
            GdnChunkRow,
        ) -> Result<(T, super::super::super::super::gdn::chunk_device::ChunkEdge)>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.validate_attention_input(index, layer, read.ready())?;
        self.validate_window_proof(&read.window)?;
        let source = self.attention_sources[index].as_ref().ok_or(Error::IdentityMismatch)?;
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
            execute(step, &read.read, row).map(|(value, edge)| (value, Some(edge)))
        });
        self.attention_authorized = None;
        if result.is_ok() {
            self.attention_sources[index] = None;
        }
        result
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
        mut consume: impl FnMut(
            usize,
            &mut QwenStepTxn<'_, 'driver>,
            &super::super::super::super::gr::DetachedGrRead,
            R,
        ) -> Result<(T, super::super::super::super::gdn::chunk_device::ChunkEdge)>,
    ) -> Result<Vec<(T, PreparedLayerRow)>> {
        let (first, end) = self.phase_span()?;
        let journal = self.gdn_chunk.as_ref().ok_or(Error::IdentityMismatch)?;
        if self.device_gdn_lease()?.is_some()
            || self.next_layer != layer.get()
            || self.next_row != first
            || self.attention_next != end
            || self.batch_layer.is_some()
            || self.attention_layer != Some(layer)
            || self.attention_authorized.is_some()
            || journal.accepted != first
            || attention.len() != end - first
            || !(1..=64).contains(&attention.len())
        {
            return Err(Error::IdentityMismatch);
        }
        let mut micro = GdnChunkMicro { start: journal.start.clone(), first, rows: Vec::new(), reads: Vec::new() };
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
        let result = (|| {
            let products = execute(&micro, self.session.mtp_context()?)?;
            if products.len() != attention.len() {
                return Err(Error::IdentityMismatch);
            }
            let mut completed = Vec::new();
            completed.try_reserve_exact(products.len()).map_err(|_| Error::InputAllocation)?;
            for (local, (read, product)) in attention.iter().zip(products).enumerate() {
                let index = first + local;
                self.validate_attention_column(index, layer, read)?;
                if self.gdn_chunk.as_ref().is_none_or(|journal| journal.accepted != index) {
                    return Err(Error::IdentityMismatch);
                }
                self.attention_authorized = Some(index);
                let prepared = self.prepare_layer_batch_internal(index, layer, |step| {
                    consume(local, step, &read.read, product).map(|(value, edge)| (value, Some(edge)))
                });
                self.attention_authorized = None;
                completed.push(prepared?);
                self.attention_sources[index] = None;
            }
            Ok(completed)
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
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
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first
            || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || self.next_layer != proof.layer.get()
            || self.next_row != end
            || self.batch_completed != first
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self
                .batch_rows
                .get(proof.index)
                .and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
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

    /// Enlist a fully completed Out row into GR using its real causal proof
    /// and current transaction, without advancing attention a second time.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_attention_output_after_causal<T>(
        &mut self,
        proof: &PreparedLayerRow,
        source: &ChunkAttentionRow,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &super::super::super::super::gr::DetachedGrRead) -> Result<T>,
    ) -> Result<T> {
        self.validate_prepared_attention_input(proof, source.ready())?;
        self.validate_window_proof(&source.window)?;
        if source.index != proof.index
            || source.layer != proof.layer
            || !Rc::ptr_eq(&self.chunk, &source.chunk)
            || proof.attention_source.as_ref().is_none_or(|actual| !Rc::ptr_eq(actual, &source.read))
        {
            return Err(Error::IdentityMismatch);
        }
        let actual = &self.rows[proof.index];
        let token = actual.token;
        let position = actual.position;
        let result = (|| {
            let mut view = self.stage_view(proof.index)?;
            let mut step = view.begin(token, position)?;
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
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }

    /// Consume the actual prepared attention proof and completed FFN read;
    /// reopening a row for routing cannot advance its causal attention twice.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn validate_prepared_ffn_read(
        &self,
        proof: &PreparedLayerRow,
        read: &super::super::super::super::gr::DetachedGrRead,
    ) -> Result<super::super::super::super::contract::TokenLayer> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first
            || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || self.next_layer != proof.layer.get()
            || self.next_row != end
            || self.batch_completed != first
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || self
                .batch_rows
                .get(proof.index)
                .and_then(Option::as_ref)
                .is_none_or(|stored| !Rc::ptr_eq(stored, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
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
