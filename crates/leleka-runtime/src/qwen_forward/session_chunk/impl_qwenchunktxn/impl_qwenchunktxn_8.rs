//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (8).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn layer(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InjectedResidual>,
    ) -> Result<InjectedResidual> {
        self.check()?;
        if self.windowed || self.batch_layer.is_some() || self.attention_layer.is_some() {
            return Err(Error::IdentityMismatch);
        }
        if layer.get() != self.next_layer
            || index != self.next_row
            || layer.get() >= 48
            || self
                .rows
                .get(index)
                .is_none_or(|r| r.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|residual| {
            step.mark_layer_complete(&residual)?;
            let position = step.position();
            self.roll_actual_pending(&mut step, layer, position)?;
            Ok(residual)
        });
        match result {
            Ok(residual) => {
                self.rows[index].completed += 1;
                self.next_row += 1;
                if self.next_row == self.rows.len() {
                    self.next_row = 0;
                    self.next_layer += 1;
                }
                Ok(residual)
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    pub(in crate::qwen_forward) fn prepare_layer_batch<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(T, PreparedLayerRow)> {
        self.prepare_layer_batch_internal(index, layer, |step| {
            execute(step).map(|prepared| (prepared, None))
        })
    }
    pub(in super::super) fn prepare_layer_batch_internal<T>(
        &mut self,
        index: usize,
        layer: LayerId,
        execute: impl FnOnce(
            &mut QwenStepTxn<'_, 'driver>,
        ) -> Result<(T, Option<super::super::super::super::gdn::chunk_device::ChunkEdge>)>,
    ) -> Result<(T, PreparedLayerRow)> {
        let (first, end) = self.phase_span()?;
        if index < first || index >= end {
            return Err(Error::IdentityMismatch);
        }
        if (self.windowed && self.attention_layer.is_none())
            || (self.attention_layer.is_some() && self.attention_authorized != Some(index))
        {
            return Err(Error::IdentityMismatch);
        }
        if layer.get() != self.next_layer
            || index != self.next_row
            || layer.get() >= 48
            || self
                .rows
                .get(index)
                .is_none_or(|r| r.completed != layer.get())
            || self.batch_layer.is_some_and(|current| current != layer)
        {
            return Err(Error::IdentityMismatch);
        }
        if self.batch_layer.is_none() {
            if index != first {
                return Err(Error::IdentityMismatch);
            }
            self.batch_rows
                .try_reserve_exact(self.rows.len())
                .map_err(|_| Error::InputAllocation)?;
            self.batch_rows.resize_with(self.rows.len(), || None);
            self.batch_layer = Some(layer);
            self.batch_completed = first;
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let position = row.position;
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        let result = execute(&mut step).and_then(|(prepared, edge)| {
            if let Some(edge) = edge {
                self.roll_device_gdn(&step, index, layer, edge)?;
            } else {
                if self.gdn_chunk.is_some() {
                    return Err(Error::IdentityMismatch);
                }
                self.roll_actual_pending(&mut step, layer, position)?;
            }
            Ok(prepared)
        });
        match result {
            Ok(prepared) => {
                let proof = Rc::new(());
                self.batch_rows[index] = Some(Rc::clone(&proof));
                self.next_row += 1;
                Ok((
                    prepared,
                    PreparedLayerRow {
                        chunk: Rc::clone(&self.chunk),
                        proof,
                        index,
                        layer,
                        window: self.window_proof(),
                        attention_source: self.attention_sources.get(index)
                            .and_then(Option::as_ref).map(|source| Rc::clone(&source.read)),
                    },
                ))
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    pub(in crate::qwen_forward) fn batch_outputs<T>(
        &mut self,
        execute: impl FnOnce(&Context<'driver>) -> Result<T>,
    ) -> Result<T> {
        let (first, end) = self.phase_span()?;
        if self.batch_layer.is_none()
            || self.next_row != end
            || self
                .batch_rows
                .get(first..end)
                .is_none_or(|rows| rows.iter().any(Option::is_none))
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
        for (index, row) in rows.iter().enumerate() {
            self.validate_ffn_row(self.micro_row_index(index)?, layer, row)?;
        }
        let result = execute(self, self.session.mtp_context()?).and_then(|value| {
            for (index, row) in rows.iter().enumerate() {
                self.validate_ffn_row(self.micro_row_index(index)?, layer, row)?;
            }
            Ok(value)
        });
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    pub(in crate::qwen_forward) fn complete_layer_batch(
        &mut self,
        proof: PreparedLayerRow,
        residual: InjectedResidual,
    ) -> Result<InjectedResidual> {
        let (first, end) = self.phase_span()?;
        self.validate_window_proof(&proof.window)?;
        if proof.index < first
            || proof.index >= end
            || self.batch_layer != Some(proof.layer)
            || !Rc::ptr_eq(&self.chunk, &proof.chunk)
            || proof.index != self.batch_completed
            || self.next_row != end
            || self
                .batch_rows
                .get(proof.index)
                .and_then(Option::as_ref)
                .is_none_or(|p| !Rc::ptr_eq(p, &proof.proof))
        {
            return Err(Error::IdentityMismatch);
        }
        let mut view = self.stage_view(proof.index)?;
        let row = &self.rows[proof.index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        // Only actual GR producer-owned finite FFN residual completes the row.
        if let Err(error) = step.mark_layer_complete(&residual) {
            self.session.note_mtp_failure(&error);
            self.aborted = true;
            return Err(error);
        }
        self.rows[proof.index].completed += 1;
        self.batch_rows[proof.index] = None;
        self.batch_completed += 1;
        if self.batch_completed == end {
            if self.windowed {
                self.next_row = end;
            } else {
                self.next_row = 0;
                self.next_layer += 1;
            }
            self.batch_layer = None;
            self.batch_rows.clear();
            self.batch_completed = 0;
            self.attention_layer = None;
            self.attention_next = if self.windowed { end } else { 0 };
            self.attention_sources.clear();
            self.attention_authorized = None;
        }
        Ok(residual)
    }
}
