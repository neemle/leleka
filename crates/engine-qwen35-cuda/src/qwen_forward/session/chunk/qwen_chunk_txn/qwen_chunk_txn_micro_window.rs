//! Lifecycle of a micro window in a windowed chunk: open on an idle transaction at the cursor, close with the exact
//! minted capability once the range is computed, advance the cursors, and the QSA priors at the start of a window.

use super::{
    ActiveMicroWindow, ChunkMicroWindow, Context, Error, LayerId, Position, QsaIndexPrior, QwenChunkTxn, Rc, Result,
    STATE_CAPACITY,
};
#[cfg(test)]
use super::{GrRole, InjectedResidual, Stage};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// A micro window opens only on an idle windowed transaction, at the cursor, for the current layer.
    fn check_micro_open(&self, layer: LayerId) -> Result<()> {
        if self.gdn_chunk.as_ref().is_some_and(|journal| journal.start.0.layer != layer) {
            return Err(Error::IdentityMismatch);
        }
        if self.micro_misaligned(layer) || self.phase_in_flight() || self.rows.iter().any(|r| r.input.is_none()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The transaction is not an idle windowed one whose cursors all sit at the micro cursor of `layer`.
    fn micro_misaligned(&self, layer: LayerId) -> bool {
        !self.windowed
            || self.finished
            || self.micro.active.is_some()
            || self.next_layer != layer.get()
            || layer.get() >= self.session.binding.layers()
            || self.micro.cursor >= self.rows.len()
            || self.next_row != self.micro.cursor
            || self.attention.next != self.micro.cursor
    }
    /// A batch or attention phase is still holding rows, sources or authorization.
    fn phase_in_flight(&self) -> bool {
        self.batch.layer.is_some()
            || self.attention.layer.is_some()
            || !self.batch.rows.is_empty()
            || !self.attention.sources.is_empty()
            || self.attention.authorized.is_some()
    }
    fn micro_width(&self) -> usize {
        #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let width = 64;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let width = self.micro.test_width;
        width
    }
    pub(in crate::qwen_forward) fn open_micro_window(&mut self, layer: LayerId) -> Result<ChunkMicroWindow> {
        self.check()?;
        self.check_micro_open(layer)?;
        let first = self.micro.cursor;
        let width = self.micro_width();
        if !(1..=64).contains(&width) {
            return Err(Error::IdentityMismatch);
        }
        let end = first.checked_add(width).ok_or(Error::Overflow)?.min(self.rows.len());
        if self.rows[first..end].iter().any(|r| r.completed != layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let proof = Rc::new(());
        self.micro.active = Some(ActiveMicroWindow { proof: Rc::clone(&proof), layer, first, end });
        Ok(ChunkMicroWindow { chunk: Rc::clone(&self.chunk), proof, layer, first, end })
    }
    /// The window is exactly the minted capability, the range is fully computed and no phase is in flight.
    fn check_micro_close(&self, window: &ChunkMicroWindow, first: usize, end: usize) -> Result<()> {
        let active = self.micro.active.as_ref().ok_or(Error::IdentityMismatch)?;
        if !self.is_minted_window(active, window, (first, end)) || !self.window_fully_computed(first, end) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The window is the capability minted for the active micro window over exactly this range.
    fn is_minted_window(&self, active: &ActiveMicroWindow, window: &ChunkMicroWindow, span: (usize, usize)) -> bool {
        let (first, end) = span;
        Rc::ptr_eq(&self.chunk, &window.chunk)
            && Rc::ptr_eq(&active.proof, &window.proof)
            && window.first == first
            && window.end == end
            && window.layer == active.layer
    }
    /// Every row of the range is computed through the current layer and no phase is in flight.
    fn window_fully_computed(&self, first: usize, end: usize) -> bool {
        self.next_row == end
            && self.attention.next == end
            && !self.phase_in_flight()
            && self.rows[first..end].iter().all(|r| r.completed == self.next_layer + 1)
    }
    /// The infallible cursor transition after a window closed; the last window moves to the next layer.
    fn advance_micro(&mut self, end: usize) {
        self.micro.active = None;
        self.micro.cursor = end;
        if end == self.rows.len() {
            self.next_layer += 1;
            self.micro.cursor = 0;
            self.next_row = 0;
            self.attention.next = 0;
        }
    }
    /// Consumes the exact minted capability; no next range can open early.
    pub(in crate::qwen_forward) fn close_micro_window(&mut self, window: ChunkMicroWindow) -> Result<()> {
        let (first, end) = self.phase_span()?;
        self.check_micro_close(&window, first, end)?;
        if let Some(journal) = &self.gdn_chunk
            && (journal.start.0.layer != window.layer || journal.accepted != end)
        {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        // Validate the all-outer barrier before changing any phase cursor.
        if end == self.rows.len() && self.rows.iter().any(|r| r.completed != self.next_layer + 1) {
            self.aborted = true;
            return Err(Error::IdentityMismatch);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        {
            self.micro.test_window_journal.try_reserve(1).map_err(|_| Error::InputAllocation)?;
            // The tuple is observed only after genuine finite completion and
            // all capability checks, before the infallible cursor transition.
            self.micro.test_window_journal.push((self.next_layer, first, end));
        }
        self.advance_micro(end);
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_use_micro2(&mut self) -> Result<()> {
        self.check()?;
        if !self.windowed
            || self.len() != 4
            || self.next_layer != 0
            || self.next_row != 0
            || self.micro.active.is_some()
            || self.rows.iter().any(|r| r.input.is_some())
        {
            return Err(Error::IdentityMismatch);
        }
        self.micro.test_width = 2;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_window_journal(&self) -> &[(u32, usize, usize)] {
        &self.micro.test_window_journal
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn check_first_layer(&self, residuals: &[Option<InjectedResidual>]) -> Result<()> {
        if !self.windowed
            || self.next_layer != 1
            || self.next_row != 0
            || self.finished
            || !self.witnesses.is_empty()
            || self.micro.active.is_some()
            || residuals.len() != self.len()
            || self.rows.iter().any(|r| r.completed != 1)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Every first-layer residual carries the row identity and finite streams; returns their total word count.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn first_layer_words(&self, residuals: &[Option<InjectedResidual>], layer: LayerId) -> Result<usize> {
        let mut words = 0usize;
        for (index, residual) in residuals.iter().enumerate() {
            let residual = residual.as_ref().ok_or(Error::IdentityMismatch)?;
            residual.validate_origin(&self.session.binding, GrRole::Ffn(0))?;
            let (token, position) = self.row_ids(index)?;
            residual.identity().validate(token, position, layer)?;
            let width = self.session.binding.dims().hc_width();
            if residual.streams().len() != width || residual.streams().iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            words = words.checked_add(residual.streams().len()).ok_or(Error::Overflow)?;
        }
        Ok(words)
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn validate_first_layer_prior(&self, layer: LayerId, end: Position) -> Result<()> {
        if self.session.gdn_layers[0] {
            self.next_gdn[0].as_ref().ok_or(Error::IdentityMismatch)?.validate(
                &self.session.binding,
                &self.session.gdn_owner,
                layer,
                end,
            )
        } else if self.session.qsa_layers[0] {
            self.next_qsa[0].as_ref().ok_or(Error::IdentityMismatch)?.validate(
                &self.session.binding,
                &self.session.qsa_owner,
                layer,
                end,
            )
        } else {
            Err(Error::InvalidLayer)
        }
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_observe_first_layer(
        &mut self,
        residuals: &[Option<InjectedResidual>],
    ) -> Result<()> {
        self.check()?;
        self.check_first_layer(residuals)?;
        let layer = LayerId::new(0, self.session.binding.layer_dimension())?;
        let words = self.first_layer_words(residuals, layer)?;
        let end = Position::new(self.end, self.session.binding.position_dimension())?;
        self.validate_first_layer_prior(layer, end)?;
        self.micro.test_partial_words = words;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_partial_words(&self) -> usize {
        self.micro.test_partial_words
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_publication_preflight_refused(&self) -> bool {
        matches!(self.validate_publish(), Err(Error::Unsupported(Stage::Executor)))
    }
    pub(in crate::qwen_forward) fn context(&self) -> Result<&Context<'driver>> {
        self.check()?;
        self.session.mtp_context()
    }
    /// The QSA slot of `layer` and the first row of the active micro window, once every phase cursor agrees.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn prompt_qsa_slot(&self, layer: LayerId) -> Result<(usize, usize)> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY
            || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get()
            || self.next_row != first
            || self.attention.layer != Some(layer)
            || self.attention.next != end
            || self.batch.layer.is_some()
            || self.attention.authorized.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((slot, first))
    }
    /// The genuine rolling state at this prompt micro's first causal row.
    /// Store an actual initial empty owner once; later validation compares the
    /// same Rc state, not a reconstructed position or a batch's final state.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prompt_qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let (slot, first) = self.prompt_qsa_slot(layer)?;
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        if self.next_qsa[slot].is_none() {
            if position.get() != 0 {
                return Err(Error::IdentityMismatch);
            }
            self.next_qsa[slot] =
                Some(QsaIndexPrior::empty(self.session.binding.clone(), &self.session.qsa_owner, layer)?);
        }
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)?;
        Ok(prior.clone())
    }
    /// Bind the initial canonical INT8 state to the actual model-owned KV bank.
    /// Existing FP16 state cannot be relabeled after a mode switch.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prompt_native_qsa_prior(
        &mut self,
        layer: LayerId,
        kv: &leleka_cuda_driver::QsaPromptKv<'_>,
    ) -> Result<QsaIndexPrior> {
        let (slot, first) = self.prompt_qsa_slot(layer)?;
        kv.validate_context(self.session.mtp_context()?)
            .map_err(super::super::super::super::qsa_index::driver_error)?;
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        self.init_native_qsa(slot, (layer, position), kv)?;
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)?;
        prior.native_snapshot(kv)?;
        Ok(prior.clone())
    }
    /// Store the actual initial empty native owner once, and only at position 0.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn init_native_qsa(
        &mut self,
        slot: usize,
        (layer, position): (LayerId, Position),
        kv: &leleka_cuda_driver::QsaPromptKv<'_>,
    ) -> Result<()> {
        if self.next_qsa[slot].is_none() {
            if position.get() != 0 {
                return Err(Error::IdentityMismatch);
            }
            self.next_qsa[slot] =
                Some(QsaIndexPrior::empty_native(self.session.binding.clone(), &self.session.qsa_owner, layer, kv)?);
        }
        Ok(())
    }
}
