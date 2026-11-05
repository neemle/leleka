//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (2).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn open_micro_window(
        &mut self,
        layer: LayerId,
    ) -> Result<ChunkMicroWindow> {
        self.check()?;
        if self
            .gdn_chunk
            .as_ref()
            .is_some_and(|journal| journal.start.0.layer != layer)
        {
            return Err(Error::IdentityMismatch);
        }
        if !self.windowed
            || self.finished
            || self.active_micro.is_some()
            || self.next_layer != layer.get()
            || layer.get() >= 48
            || self.micro_cursor >= self.rows.len()
            || self.next_row != self.micro_cursor
            || self.attention_next != self.micro_cursor
            || self.batch_layer.is_some()
            || self.attention_layer.is_some()
            || !self.batch_rows.is_empty()
            || !self.attention_sources.is_empty()
            || self.attention_authorized.is_some()
            || self.rows.iter().any(|r| r.input.is_none())
        {
            return Err(Error::IdentityMismatch);
        }
        let first = self.micro_cursor;
        let width = 64;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let width = self.test_micro_width;
        if !(1..=64).contains(&width) {
            return Err(Error::IdentityMismatch);
        }
        let end = first
            .checked_add(width)
            .ok_or(Error::Overflow)?
            .min(self.rows.len());
        if self.rows[first..end]
            .iter()
            .any(|r| r.completed != layer.get())
        {
            return Err(Error::IdentityMismatch);
        }
        let proof = Rc::new(());
        self.active_micro = Some(ActiveMicroWindow {
            proof: Rc::clone(&proof),
            layer,
            first,
            end,
        });
        Ok(ChunkMicroWindow {
            chunk: Rc::clone(&self.chunk),
            proof,
            layer,
            first,
            end,
        })
    }
    /// Consumes the exact minted capability; no next range can open early.
    pub(in crate::qwen_forward) fn close_micro_window(
        &mut self,
        window: ChunkMicroWindow,
    ) -> Result<()> {
        let (first, end) = self.phase_span()?;
        let active = self.active_micro.as_ref().ok_or(Error::IdentityMismatch)?;
        if !Rc::ptr_eq(&self.chunk, &window.chunk)
            || !Rc::ptr_eq(&active.proof, &window.proof)
            || window.first != first
            || window.end != end
            || window.layer != active.layer
            || self.next_row != end
            || self.attention_next != end
            || self.batch_layer.is_some()
            || self.attention_layer.is_some()
            || !self.batch_rows.is_empty()
            || !self.attention_sources.is_empty()
            || self.attention_authorized.is_some()
            || self.rows[first..end]
                .iter()
                .any(|r| r.completed != self.next_layer + 1)
        {
            return Err(Error::IdentityMismatch);
        }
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
            self.test_window_journal
                .try_reserve(1)
                .map_err(|_| Error::InputAllocation)?;
            // The tuple is observed only after genuine finite completion and
            // all capability checks, before the infallible cursor transition.
            self.test_window_journal.push((self.next_layer, first, end));
        }
        self.active_micro = None;
        self.micro_cursor = end;
        if end == self.rows.len() {
            self.next_layer += 1;
            self.micro_cursor = 0;
            self.next_row = 0;
            self.attention_next = 0;
        }
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_use_micro2(&mut self) -> Result<()> {
        self.check()?;
        if !self.windowed
            || self.len() != 4
            || self.next_layer != 0
            || self.next_row != 0
            || self.active_micro.is_some()
            || self.rows.iter().any(|r| r.input.is_some())
        {
            return Err(Error::IdentityMismatch);
        }
        self.test_micro_width = 2;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_window_journal(&self) -> &[(u32, usize, usize)] {
        &self.test_window_journal
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_observe_first_layer(
        &mut self,
        residuals: &[Option<InjectedResidual>],
    ) -> Result<()> {
        self.check()?;
        if !self.windowed
            || self.next_layer != 1
            || self.next_row != 0
            || self.finished
            || !self.witnesses.is_empty()
            || self.active_micro.is_some()
            || residuals.len() != self.len()
            || self.rows.iter().any(|r| r.completed != 1)
        {
            return Err(Error::IdentityMismatch);
        }
        let layer = LayerId::new(0, Dimension::new(48)?)?;
        let mut words = 0usize;
        for (index, residual) in residuals.iter().enumerate() {
            let residual = residual.as_ref().ok_or(Error::IdentityMismatch)?;
            residual.validate_origin(&self.session.binding, GrRole::Ffn(0))?;
            let (token, position) = self.row_ids(index)?;
            residual.identity().validate(token, position, layer)?;
            if residual.streams().len() != 10240
                || residual.streams().iter().any(|v| !v.is_finite())
            {
                return Err(Error::NonFinite);
            }
            words = words
                .checked_add(residual.streams().len())
                .ok_or(Error::Overflow)?;
        }
        let end = Position::new(self.end, crate::qwen_forward::contract::position_dimension())?;
        if self.session.gdn_layers[0] {
            self.next_gdn[0]
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
        } else if self.session.qsa_layers[0] {
            self.next_qsa[0]
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .validate(&self.session.binding, &self.session.qsa_owner, layer, end)?;
        } else {
            return Err(Error::InvalidLayer);
        }
        self.test_partial_words = words;
        Ok(())
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_partial_words(&self) -> usize {
        self.test_partial_words
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn test_publication_preflight_refused(&self) -> bool {
        matches!(
            self.validate_publish(),
            Err(Error::Unsupported(Stage::Executor))
        )
    }
    pub(in crate::qwen_forward) fn context(&self) -> Result<&Context<'driver>> {
        self.check()?;
        self.session.mtp_context()
    }
    /// The genuine rolling state at this prompt micro's first causal row.
    /// Store an actual initial empty owner once; later validation compares the
    /// same Rc state, not a reconstructed position or a batch's final state.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prompt_qsa_prior(&mut self, layer: LayerId) -> Result<QsaIndexPrior> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get() || self.next_row != first
            || self.attention_layer != Some(layer) || self.attention_next != end
            || self.batch_layer.is_some() || self.attention_authorized.is_some()
        { return Err(Error::IdentityMismatch); }
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        if self.next_qsa[slot].is_none() {
            if position.get() != 0 { return Err(Error::IdentityMismatch); }
            self.next_qsa[slot] = Some(QsaIndexPrior::empty(
                self.session.binding.clone(), &self.session.qsa_owner, layer,
            )?);
        }
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)?;
        Ok(prior.clone())
    }
    /// Bind the initial canonical INT8 state to the actual model-owned KV bank.
    /// Existing FP16 state cannot be relabeled after a mode switch.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prompt_native_qsa_prior(
        &mut self, layer: LayerId, kv: &leleka_cuda_driver::QsaPromptKv<'_>,
    ) -> Result<QsaIndexPrior> {
        let (first, end) = self.phase_span()?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY || !self.session.qsa_layers[slot]
            || self.next_layer != layer.get() || self.next_row != first
            || self.attention_layer != Some(layer) || self.attention_next != end
            || self.batch_layer.is_some() || self.attention_authorized.is_some()
        { return Err(Error::IdentityMismatch); }
        kv.validate_context(self.session.mtp_context()?).map_err(super::super::super::super::qsa_index::driver_error)?;
        let position = self.rows.get(first).ok_or(Error::InvalidPosition)?.position;
        if self.next_qsa[slot].is_none() {
            if position.get() != 0 { return Err(Error::IdentityMismatch); }
            self.next_qsa[slot] = Some(QsaIndexPrior::empty_native(
                self.session.binding.clone(), &self.session.qsa_owner, layer, kv,
            )?);
        }
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::IdentityMismatch)?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, position)?;
        prior.native_snapshot(kv)?;
        Ok(prior.clone())
    }
}
