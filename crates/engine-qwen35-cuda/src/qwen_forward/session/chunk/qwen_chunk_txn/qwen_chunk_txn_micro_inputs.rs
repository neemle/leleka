//! Inputs of a micro window: the layer-one PLE window and the attention window, prepared row by row in causal order
//! while the GR reads complete as one device batch. No row capability is published until the whole batch has
//! completed.

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
use super::super::super::super::gr::{DetachedGrRead, GrMicroInput};
use super::{
    ChunkAttentionRow, Error, GrRole, InputReady, LayerId, PlePrior, QwenChunkTxn, QwenStepTxn, Result, Stage,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn input(
        &mut self,
        index: usize,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InputReady>,
    ) -> Result<()> {
        if self.next_layer != 0 || self.next_row != 0 || self.rows.get(index).is_none_or(|r| r.input.is_some()) {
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
    /// A failed result poisons the MTP device state (when it is a CUDA failure) and aborts the transaction.
    pub(super) fn settle_failure<T>(&mut self, result: &Result<T>) {
        if let Err(error) = result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
    }
    /// The cursors sit at the start of the layer-one window with no attention or batch phase open.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn ple_micro_cursors_off(&self, layer: LayerId, first: usize) -> bool {
        layer.get() != 1
            || self.next_layer != 1
            || self.next_row != first
            || self.attention.next != first
            || self.batch.layer.is_some()
            || self.attention.layer.is_some()
    }
    /// The layer-one PLE window is complete, idle and has no device GDN lease.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_ple_micro(&self, layer: LayerId, first: usize, end: usize) -> Result<()> {
        if self.ple_micro_cursors_off(layer, first)
            || self.device_gdn_lease()?.is_some()
            || !(1..=64).contains(&(end - first))
            || self.rows[first..end].iter().any(|row| row.completed != 1)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// One row of the PLE window, staged on a private view of the session.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn ple_micro_input<T>(
        &self,
        (index, first): (usize, usize),
        prior: &PlePrior,
        prepare: &mut impl FnMut(usize, &QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<T> {
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = Some(row.input.clone().ok_or(Error::Unsupported(Stage::Input))?);
        step.completed_layers = row.completed;
        if index == first {
            step.validate_ple_prior(prior)?;
        }
        prepare(index, &step)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn ple_micro_inputs<T>(
        &self,
        (first, end): (usize, usize),
        mut prepare: impl FnMut(usize, &QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(PlePrior, Vec<T>)> {
        let prior = self.next_ple.clone().ok_or(Error::Unsupported(Stage::Input))?;
        if prior.next_position() != self.rows[first].position.get() {
            return Err(Error::IdentityMismatch);
        }
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(end - first).map_err(|_| Error::InputAllocation)?;
        for index in first..end {
            inputs.push(self.ple_micro_input((index, first), &prior, &mut prepare)?);
        }
        Ok((prior, inputs))
    }
    /// Read immutable PLE inputs from the actual current layer-one window.
    /// This grants no pending history and advances no causal cursor. The
    /// batch producer still has to complete; chronological consumption below
    /// validates each pending history against the genuine rolling prior.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_ple_micro_inputs<T>(
        &mut self,
        layer: LayerId,
        prepare: impl FnMut(usize, &QwenStepTxn<'_, 'driver>) -> Result<T>,
    ) -> Result<(PlePrior, Vec<T>)> {
        let (first, end) = self.phase_span()?;
        self.check_ple_micro(layer, first, end)?;
        let result = self.ple_micro_inputs((first, end), prepare);
        self.settle_failure(&result);
        result
    }
    /// The micro window is the next causal range of `layer`, with every row complete up to the layer before it.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_attention_micro(&self, layer: LayerId, first: usize, end: usize) -> Result<()> {
        if layer.get() != self.next_layer
            || layer.get() >= self.session.binding.layers()
            || self.next_row != first
            || self.attention.next != first
            || self.batch.layer.is_some()
            || self.attention.layer.is_some_and(|old| old != layer)
            || !(1..=64).contains(&(end - first))
            || self.rows[first..end].iter().any(|row| row.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Allocate the per-row source slots on the first window of the layer; the window must still be unread.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn admit_attention_sources(&mut self, layer: LayerId, first: usize, end: usize) -> Result<()> {
        self.open_attention_sources(layer)?;
        if self.attention.sources.len() != self.rows.len()
            || self.attention.sources[first..end].iter().any(Option::is_some)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attention_micro_row(
        &mut self,
        layer: LayerId,
        index: usize,
        prepare: &mut impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>) -> Result<GrMicroInput>,
    ) -> Result<GrMicroInput> {
        if self.attention.next != index {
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
        self.admit_row_ple(&mut step, layer, (index, position))?;
        self.attention.next += 1;
        Ok(input)
    }
    /// Every row of the window is prepared chronologically; the device batch has not run yet.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attention_micro_inputs(
        &mut self,
        layer: LayerId,
        (first, end): (usize, usize),
        mut prepare: impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>) -> Result<GrMicroInput>,
    ) -> Result<Vec<GrMicroInput>> {
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(end - first).map_err(|_| Error::InputAllocation)?;
        for index in first..end {
            inputs.push(self.attention_micro_row(layer, index, &mut prepare)?);
        }
        Ok(inputs)
    }
    /// Validate every completed producer before publishing even the
    /// first row. Token/position/role come from this actual transaction.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_attention_reads(
        &self,
        layer: LayerId,
        (first, end): (usize, usize),
        reads: &[DetachedGrRead],
    ) -> Result<()> {
        if reads.len() != end - first || self.attention.next != end {
            return Err(Error::IdentityMismatch);
        }
        for (row, read) in self.rows[first..end].iter().zip(reads) {
            read.ready().validate_origin(&self.session.binding, GrRole::Attention(layer.get()))?;
            read.ready().identity().validate(row.token, row.position, layer)?;
        }
        Ok(())
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn publish_attention_rows(
        &mut self,
        layer: LayerId,
        first: usize,
        reads: Vec<DetachedGrRead>,
    ) -> Result<Vec<ChunkAttentionRow>> {
        let mut completed = Vec::new();
        completed.try_reserve_exact(reads.len()).map_err(|_| Error::InputAllocation)?;
        for (index, read) in (first..first + reads.len()).zip(reads) {
            completed.push(self.publish_attention_source(layer, index, read));
        }
        Ok(completed)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn attention_micro_rows(
        &mut self,
        layer: LayerId,
        span: (usize, usize),
        prepare: impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>) -> Result<GrMicroInput>,
        execute: impl FnOnce(Vec<GrMicroInput>) -> Result<Vec<DetachedGrRead>>,
    ) -> Result<Vec<ChunkAttentionRow>> {
        self.admit_attention_sources(layer, span.0, span.1)?;
        let inputs = self.attention_micro_inputs(layer, span, prepare)?;
        let reads = execute(inputs)?;
        self.check_attention_reads(layer, span, &reads)?;
        self.publish_attention_rows(layer, span.0, reads)
    }
    /// Prepare one genuine micro-window chronologically, then complete its GR
    /// reads as one device batch. PLE remains causal: each real pending history
    /// is admitted before preparing the following position. None of the GR row
    /// capabilities is published until the entire actual batch has completed.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn read_attention_micro(
        &mut self,
        layer: LayerId,
        prepare: impl FnMut(usize, &mut QwenStepTxn<'_, 'driver>) -> Result<GrMicroInput>,
        execute: impl FnOnce(Vec<GrMicroInput>) -> Result<Vec<DetachedGrRead>>,
    ) -> Result<Vec<ChunkAttentionRow>> {
        let span = self.phase_span()?;
        self.check_attention_micro(layer, span.0, span.1)?;
        let result = self.attention_micro_rows(layer, span, prepare, execute);
        self.settle_failure(&result);
        result
    }
}
