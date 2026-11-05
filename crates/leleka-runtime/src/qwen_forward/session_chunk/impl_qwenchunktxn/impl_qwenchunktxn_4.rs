//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (4).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn input(
        &mut self,
        index: usize,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InputReady>,
    ) -> Result<()> {
        if self.next_layer != 0
            || self.next_row != 0
            || self.rows.get(index).is_none_or(|r| r.input.is_some())
        {
            return Err(Error::IdentityMismatch);
        }
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        let result = execute(&mut step).and_then(|input| step.stage_input(input));
        match result {
            Ok(input) => {
                self.rows[index].input = Some(input);
                Ok(())
            }
            Err(error) => {
                self.session.note_mtp_failure(&error);
                self.aborted = true;
                Err(error)
            }
        }
    }
    /// Read immutable PLE inputs from the actual current layer-one window.
    /// This grants no pending history and advances no causal cursor. The
    /// batch producer still has to complete; chronological consumption below
    /// validates each pending history against the genuine rolling prior.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_ple_micro_inputs<T>(
        &mut self,
        layer: LayerId,
        mut prepare: impl FnMut(usize, &QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(PlePrior, Vec<T>)> {
        let (first, end) = self.phase_span()?;
        if layer.get() != 1 || self.next_layer != 1
            || self.next_row != first || self.attention_next != first
            || self.batch_layer.is_some() || self.attention_layer.is_some()
            || self.device_gdn_lease()?.is_some()
            || !(1..=64).contains(&(end - first))
            || self.rows[first..end].iter().any(|row| row.completed != 1)
        {
            return Err(Error::IdentityMismatch);
        }
        let result = (|| {
            let prior = self.next_ple.clone().ok_or(Error::Unsupported(Stage::Input))?;
            if prior.next_position() != self.rows[first].position.get() {
                return Err(Error::IdentityMismatch);
            }
            let mut inputs = Vec::new();
            inputs.try_reserve_exact(end-first).map_err(|_| Error::InputAllocation)?;
            for index in first..end {
                let mut view = self.stage_view(index)?;
                let row = &self.rows[index];
                let mut step = view.begin(row.token, row.position)?;
                step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
                step.completed_layers = row.completed;
                if index == first { step.validate_ple_prior(&prior)?; }
                inputs.push(prepare(index, &step)?);
            }
            Ok((prior, inputs))
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    /// Prepare one genuine micro-window chronologically, then complete its GR
    /// reads as one device batch. PLE remains causal: each real pending history
    /// is admitted before preparing the following position. None of the GR row
    /// capabilities is published until the entire actual batch has completed.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn read_attention_micro(
        &mut self,
        layer: LayerId,
        mut prepare: impl FnMut(
            usize,
            &mut QwenStepTxn<'_, 'driver>,
        ) -> Result<super::super::super::super::gr::GrMicroInput>,
        execute: impl FnOnce(
            Vec<super::super::super::super::gr::GrMicroInput>,
        ) -> Result<Vec<super::super::super::super::gr::DetachedGrRead>>,
    ) -> Result<Vec<ChunkAttentionRow>> {
        let (first, end) = self.phase_span()?;
        if layer.get() != self.next_layer
            || layer.get() >= 48
            || self.next_row != first
            || self.attention_next != first
            || self.batch_layer.is_some()
            || self.attention_layer.is_some_and(|old| old != layer)
            || !(1..=64).contains(&(end - first))
            || self.rows[first..end]
                .iter()
                .any(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let result = (|| {
            if self.attention_layer.is_none() {
                self.attention_sources
                    .try_reserve_exact(self.rows.len())
                    .map_err(|_| Error::InputAllocation)?;
                self.attention_sources.resize_with(self.rows.len(), || None);
                self.attention_layer = Some(layer);
            }
            if self.attention_sources.len() != self.rows.len()
                || self.attention_sources[first..end].iter().any(Option::is_some)
            {
                return Err(Error::IdentityMismatch);
            }
            let mut inputs = Vec::new();
            inputs
                .try_reserve_exact(end - first)
                .map_err(|_| Error::InputAllocation)?;
            for index in first..end {
                if self.attention_next != index {
                    return Err(Error::IdentityMismatch);
                }
                let mut view = self.stage_view(index)?;
                let row = &self.rows[index];
                let token = row.token;
                let position = row.position;
                let mut step = view.begin(token, position)?;
                step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
                step.completed_layers = row.completed;
                let input = prepare(index, &mut step)?;
                input.validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
                input.identity().validate(token, position, layer)?;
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
                inputs.push(input);
                self.attention_next += 1;
            }
            let reads = execute(inputs)?;
            if reads.len() != end - first || self.attention_next != end {
                return Err(Error::IdentityMismatch);
            }
            // Validate every completed producer before publishing even the
            // first row. Token/position/role come from this actual transaction.
            for (row, read) in self.rows[first..end].iter().zip(&reads) {
                read.ready()
                    .validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
                read.ready().identity().validate(row.token, row.position, layer)?;
            }
            let mut completed = Vec::new();
            completed
                .try_reserve_exact(reads.len())
                .map_err(|_| Error::InputAllocation)?;
            for (index, read) in (first..end).zip(reads) {
                let proof = Rc::new(());
                let read = Rc::new(read);
                self.attention_sources[index] = Some(AttentionSource {
                    proof: Rc::clone(&proof),
                    read: Rc::clone(&read),
                });
                completed.push(ChunkAttentionRow {
                    chunk: Rc::clone(&self.chunk),
                    proof,
                    index,
                    layer,
                    read,
                    window: self.window_proof(),
                });
            }
            Ok(completed)
        })();
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
}
