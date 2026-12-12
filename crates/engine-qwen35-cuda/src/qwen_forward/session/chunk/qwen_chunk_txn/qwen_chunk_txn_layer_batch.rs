//! Batched layer passes of a chunk: the row cursor of the unwindowed layer pass, opening and completing the batch of
//! a layer, minting `PreparedLayerRow` capabilities and checking batch outputs and FFN rows against their seals.

use super::super::super::super::gdn::chunk_device::ChunkEdge;
use super::{
    ChunkFfnRow, Context, Error, InjectedResidual, LayerId, Position, PreparedLayerRow, QwenChunkTxn, QwenSession,
    QwenStepTxn, Rc, Result, Stage,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// The step of row `index` over a fresh stage view: its input and completed-layer count come from the row.
    pub(super) fn row_step<'v>(
        &self,
        view: &'v mut QwenSession<'driver>,
        index: usize,
    ) -> Result<QwenStepTxn<'v, 'driver>> {
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        Ok(step)
    }
    /// The unwindowed layer pass runs the next row of the current layer with no batch or attention phase open.
    fn check_layer_row(&self, index: usize, layer: LayerId) -> Result<()> {
        if self.windowed || self.batch.layer.is_some() || self.attention.layer.is_some() {
            return Err(Error::IdentityMismatch);
        }
        if layer.get() != self.next_layer
            || index != self.next_row
            || layer.get() >= self.session.binding.layers()
            || self.rows.get(index).is_none_or(|r| r.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn layer(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InjectedResidual>,
    ) -> Result<InjectedResidual> {
        self.check()?;
        self.check_layer_row(index, layer)?;
        let mut view = self.stage_view(index)?;
        let mut step = self.row_step(&mut view, index)?;
        let result = execute(&mut step).and_then(|residual| {
            step.mark_layer_complete(&residual)?;
            let position = step.position();
            self.roll_actual_pending(&mut step, layer, position)?;
            Ok(residual)
        });
        self.settle_failure(&result);
        if result.is_ok() {
            self.rows[index].completed += 1;
            self.next_row += 1;
            if self.next_row == self.rows.len() {
                self.next_row = 0;
                self.next_layer += 1;
            }
        }
        result
    }
    pub(in crate::qwen_forward) fn prepare_layer_batch<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.prepare_layer_batch_internal(index, layer, |step| execute(step).map(|prepared| (prepared, None)))
    }
    /// The attention phase does not authorise this row for a batch.
    fn batch_gate_closed(&self, index: usize) -> bool {
        (self.windowed && self.attention.layer.is_none())
            || (self.attention.layer.is_some() && self.attention.authorized != Some(index))
    }
    /// The row is not the next row of `layer`, or the open batch belongs to another layer.
    fn batch_cursor_off(&self, index: usize, layer: LayerId) -> bool {
        layer.get() != self.next_layer
            || index != self.next_row
            || layer.get() >= self.session.binding.layers()
            || self.rows.get(index).is_none_or(|r| r.completed != layer.get())
            || self.batch.layer.is_some_and(|current| current != layer)
    }
    /// The row is inside the active phase and is the next one of `layer`, whose batch it may open or continue.
    fn check_batch_row(&self, index: usize, layer: LayerId, (first, end): (usize, usize)) -> Result<()> {
        if index < first || index >= end {
            return Err(Error::IdentityMismatch);
        }
        if self.batch_gate_closed(index) {
            return Err(Error::IdentityMismatch);
        }
        if self.batch_cursor_off(index, layer) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The first row of a layer opens its batch.
    fn open_batch(&mut self, index: usize, layer: LayerId, first: usize) -> Result<()> {
        if self.batch.layer.is_none() {
            if index != first {
                return Err(Error::IdentityMismatch);
            }
            self.batch.rows.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
            self.batch.rows.resize_with(self.rows.len(), || None);
            self.batch.layer = Some(layer);
            self.batch.completed = first;
        }
        Ok(())
    }
    /// A device-GDN row rolls its edge; any other row rolls its actual pending states and may not follow a GDN chunk.
    fn roll_batch_row(
        &mut self,
        step: &mut QwenStepTxn<'_, 'driver>,
        (index, layer, position): (usize, LayerId, Position),
        edge: Option<ChunkEdge>,
    ) -> Result<()> {
        if let Some(edge) = edge {
            return self.roll_device_gdn(step, index, layer, edge);
        }
        if self.gdn_chunk.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.roll_actual_pending(step, layer, position)
    }
    /// Record the prepared row in its batch and mint its capability.
    fn mint_batch_row(&mut self, index: usize, layer: LayerId) -> PreparedLayerRow {
        let proof = Rc::new(());
        self.batch.rows[index] = Some(Rc::clone(&proof));
        self.next_row += 1;
        PreparedLayerRow {
            chunk: Rc::clone(&self.chunk),
            proof,
            index,
            layer,
            window: self.window_proof(),
            attention_source: self
                .attention
                .sources
                .get(index)
                .and_then(Option::as_ref)
                .map(|source| Rc::clone(&source.read)),
        }
    }
    pub(in super::super) fn prepare_layer_batch_internal<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<(T, Option<ChunkEdge>)>,
    ) -> Result<(T, PreparedLayerRow)> {
        let (first, end) = self.phase_span()?;
        self.check_batch_row(index, layer, (first, end))?;
        self.open_batch(index, layer, first)?;
        let mut view = self.stage_view(index)?;
        let position = self.rows[index].position;
        let mut step = self.row_step(&mut view, index)?;
        let result = execute(&mut step).and_then(|(prepared, edge)| {
            self.roll_batch_row(&mut step, (index, layer, position), edge)?;
            Ok(prepared)
        });
        self.settle_failure(&result);
        result.map(|prepared| (prepared, self.mint_batch_row(index, layer)))
    }
    pub(in crate::qwen_forward) fn batch_outputs<T>(
        &mut self,
        execute: impl FnOnce(&Context<'driver>) -> Result<T>,
    ) -> Result<T> {
        let (first, end) = self.phase_span()?;
        if self.batch.layer.is_none()
            || self.next_row != end
            || self.batch.rows.get(first..end).is_none_or(|rows| rows.iter().any(Option::is_none))
        {
            return Err(Error::IdentityMismatch);
        }
        let result = execute(self.session.mtp_context()?);
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    /// Every FFN row of the micro window is still the sealed row of its index.
    fn validate_ffn_rows(&self, layer: LayerId, rows: &[ChunkFfnRow]) -> Result<()> {
        for (index, row) in rows.iter().enumerate() {
            self.validate_ffn_row(self.micro_row_index(index)?, layer, row)?;
        }
        Ok(())
    }
    /// Closed experimental FFN execution retains an immutable borrow of the
    /// actual transaction, so every D2D copy can revalidate its real row seal.
    pub(in crate::qwen_forward) fn batch_outputs_ffn<T>(
        &mut self,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        execute: impl FnOnce(&Self, &Context<'driver>) -> Result<T>,
    ) -> Result<T> {
        if rows.len() != self.micro_len()? || !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        self.validate_ffn_rows(layer, rows)?;
        let result = execute(self, self.session.mtp_context()?).and_then(|value| {
            self.validate_ffn_rows(layer, rows)?;
            Ok(value)
        });
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    /// The proof is the next uncompleted row of the live batch, and every row of the window has been prepared.
    fn check_complete_row(&self, proof: &PreparedLayerRow, (first, end): (usize, usize)) -> Result<()> {
        if proof.index < first
            || proof.index >= end
            || self.batch.layer != Some(proof.layer)
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || proof.index != self.batch.completed
            || self.next_row != end
            || self.batch.rows.get(proof.index).and_then(Option::as_ref).is_none_or(|p| !Rc::ptr_eq(p, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The last completed row closes the batch and the attention phase; the transaction moves to the next layer.
    fn close_batch(&mut self, end: usize) {
        if self.windowed {
            self.next_row = end;
        } else {
            self.next_row = 0;
            self.next_layer += 1;
        }
        self.batch.layer = None;
        self.batch.rows.clear();
        self.batch.completed = 0;
        self.attention.layer = None;
        self.attention.next = if self.windowed { end } else { 0 };
        self.attention.sources.clear();
        self.attention.authorized = None;
    }
    pub(in crate::qwen_forward) fn complete_layer_batch(
        &mut self,
        proof: PreparedLayerRow,
        residual: InjectedResidual,
    ) -> Result<InjectedResidual> {
        let span = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        self.check_complete_row(&proof, span)?;
        let mut view = self.stage_view(proof.index)?;
        let mut step = self.row_step(&mut view, proof.index)?;
        // Only actual GR producer-owned finite FFN residual completes the row.
        let marked = step.mark_layer_complete(&residual);
        self.settle_failure(&marked);
        marked?;
        self.rows[proof.index].completed += 1;
        self.batch.rows[proof.index] = None;
        self.batch.completed += 1;
        if self.batch.completed == span.1 {
            self.close_batch(span.1);
        }
        Ok(residual)
    }
}
