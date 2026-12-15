//! Journal of the complete per-row states of a verification window (GDN, QSA, PLE priors at each row end), their
//! validation, and the window finish: the head on the actual row state and one residual witness per row.

use super::{
    ChunkRowResidual, Error, GrRole, InjectedResidual, LayerId, Position, PrefixState, QwenChunkTxn, QwenStepTxn, Rc,
    Result, Row, STATE_CAPACITY, Stage, TokenId, TokenLayer, VerificationJournal,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// Journal the consumed GDN prior of `index` once; it must validate at the row end.
    fn record_gdn_prior(&mut self, index: usize, layer: LayerId, end: Position) -> Result<()> {
        let slot = layer.get() as usize;
        let prior = self.next_gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?;
        prior.validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
        let state = journal_state_mut(&mut self.verification, index)?;
        if state.gdn[slot].is_some() {
            return Err(Error::IdentityMismatch);
        }
        state.gdn[slot] = Some(prior.clone());
        Ok(())
    }
    /// Journal the consumed QSA prior of `index` once; it must validate at the row end.
    fn record_qsa_prior(&mut self, index: usize, layer: LayerId, end: Position) -> Result<()> {
        let slot = layer.get() as usize;
        let prior = self.next_qsa[slot].as_ref().ok_or(Error::Unsupported(Stage::QsaIndex))?;
        prior.validate(&self.session.binding, &self.session.qsa_owner, layer, end)?;
        let state = journal_state_mut(&mut self.verification, index)?;
        if state.qsa[slot].is_some() {
            return Err(Error::IdentityMismatch);
        }
        state.qsa[slot] = Some(prior.clone());
        Ok(())
    }
    pub(in super::super::super) fn record_verification_prior(
        &mut self,
        index: usize,
        layer: LayerId,
        position: Position,
    ) -> Result<()> {
        if self.verification.is_none() {
            return Ok(());
        }
        let end = self.verification_row_position(index, position)?;
        let slot = layer.get() as usize;
        if slot >= STATE_CAPACITY {
            return Err(Error::InvalidLayer);
        }
        // Only the consumed producer prior is cloned; no numeric constructor,
        // stale initial state or advanced metadata is used for a prefix.
        if self.session.gdn_layers[slot] {
            self.record_gdn_prior(index, layer, end)
        } else if self.session.qsa_layers[slot] {
            self.record_qsa_prior(index, layer, end)
        } else {
            Err(Error::InvalidLayer)
        }
    }
    /// A GDN slot of a verified row: the device proof (and the replayed prior when present), or the prior alone.
    fn validate_state_gdn(
        &self,
        state: &PrefixState,
        (slot, layer): (usize, LayerId),
        (index, row, end): (usize, &Row, Position),
    ) -> Result<()> {
        if !self.session.gdn_layers[slot] {
            return if state.gdn[slot].is_some() || state.device_gdn[slot].is_some() {
                Err(Error::IdentityMismatch)
            } else {
                Ok(())
            };
        }
        if let Some(lease) = self.verification.as_ref().and_then(|j| j.device_lease.as_ref()) {
            let device = state.device_gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?;
            device.validate(lease, layer, index, TokenLayer::new(row.token, row.position, layer))?;
            if let Some(prior) = &state.gdn[slot] {
                prior.validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
            }
            return Ok(());
        }
        state.gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?.validate(
            &self.session.binding,
            &self.session.gdn_owner,
            layer,
            end,
        )
    }
    /// A QSA slot of a verified row holds its index prior at the row end; other slots hold none.
    fn validate_state_qsa(&self, state: &PrefixState, (slot, layer): (usize, LayerId), end: Position) -> Result<()> {
        if !self.session.qsa_layers[slot] {
            return if state.qsa[slot].is_some() { Err(Error::IdentityMismatch) } else { Ok(()) };
        }
        state.qsa[slot].as_ref().ok_or(Error::Unsupported(Stage::QsaIndex))?.validate(
            &self.session.binding,
            &self.session.qsa_owner,
            layer,
            end,
        )
    }
    /// A PLE model journals a PLE prior at the row end; other models journal none.
    fn validate_state_ple(&self, state: &PrefixState, end: Position) -> Result<()> {
        if self.session.ple_required {
            state.ple.as_ref().ok_or(Error::Unsupported(Stage::Input))?.validate(
                &self.session.binding,
                &self.session.ple_owner,
                end,
            )?;
        } else if state.ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// Every GDN and QSA slot of the journaled row state stands at the row end.
    fn validate_state_slots(&self, state: &PrefixState, (index, row): (usize, &Row), end: Position) -> Result<()> {
        for slot in 0..(self.session.binding.layers() as usize).min(STATE_CAPACITY) {
            let layer = LayerId::new(slot as u64, self.session.binding.layer_dimension())?;
            self.validate_state_gdn(state, (slot, layer), (index, row, end))?;
            self.validate_state_qsa(state, (slot, layer), end)?;
        }
        Ok(())
    }
    pub(in super::super::super) fn validate_verification_state(&self, index: usize) -> Result<&PrefixState> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        if row.completed != self.session.binding.layers() || self.gdn_chunk.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let end = Position::new(
            row.position.get().checked_add(1).ok_or(Error::Overflow)?,
            self.session.binding.position_dimension(),
        )?;
        let state = journal_state(&self.verification, index)?;
        self.validate_state_ple(state, end)?;
        self.validate_state_slots(state, (index, row), end)?;
        Ok(state)
    }

    pub(in crate::qwen_forward) fn finish_mtp_verification(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        mut execute_head: impl FnMut(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        let result = self.finish_mtp_verification_inner(residuals, &mut execute_head);
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    /// The verification transaction has every layer done, no witness yet and no known next token.
    fn check_mtp_finishable(&self, residuals: &[Option<InjectedResidual>]) -> Result<()> {
        if self.finished
            || self.known_next.is_some()
            || self.verification.as_ref().is_none_or(|j| j.states.len() != self.rows.len())
            || self.next_layer != self.session.binding.layers()
            || self.next_row != 0
            || self.micro.active.is_some()
            || self.micro.cursor != 0
            || residuals.len() != self.rows.len()
            || !self.witnesses.is_empty()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The head runs on the actual complete row state, never the full chunk's final state relabelled with an
    /// intermediate position.
    fn verification_head(
        &self,
        index: usize,
        residual: &InjectedResidual,
        execute_head: &mut impl FnMut(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<TokenId> {
        let row = &self.rows[index];
        let state = self.validate_verification_state(index)?;
        let mut view = self.stage_view(index)?;
        view.ple_state = state.ple.clone();
        if self.device_gdn_lease()?.is_none() || state.gdn.iter().any(Option::is_some) {
            view.gdn_states = state.gdn.clone();
        }
        // Device-only rows keep original unused canonical priors in the head
        // view; actual current provisional rows were authenticated above.
        // A diagnostic snapshot uses only real replay-materialized states.
        view.qsa_states = state.qsa.clone();
        let mut step = view.begin(row.token, row.position)?;
        step.input = row.input.clone();
        step.completed_layers = self.session.binding.layers();
        let head = execute_head(&mut step, residual)?;
        if step.forward_output != Some(head) || step.prefill_finished {
            return Err(Error::IdentityMismatch);
        }
        Ok(head)
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn observe_verification_row(&self, index: usize, head: TokenId, residual: &InjectedResidual) -> Result<()> {
        if !crate::qwen_forward::mtp_decode::batch_gpu::collecting() {
            return Ok(());
        }
        // Observation of the validated completed journal, never a
        // session/Origin constructor or publication/restore authority.
        let row = &self.rows[index];
        let state = journal_state(&self.verification, index)?;
        let snapshot = super::super::super::super::ResetReplaySnapshot {
            binding: self.session.binding.clone(),
            predecessors: [row.predecessors[1], i32::try_from(row.token.get()).map_err(|_| Error::InvalidToken)?],
            next_position: row.position.get().checked_add(1).ok_or(Error::Overflow)?,
            layer_count: self.session.layer_count,
            ple_required: self.session.ple_required,
            ple: state.ple.clone(),
            gdn_layers: self.session.gdn_layers,
            gdn: state.gdn.clone(),
            qsa_layers: self.session.qsa_layers,
            qsa: state.qsa.clone(),
        };
        crate::qwen_forward::mtp_decode::batch_gpu::collect_row(
            row.token,
            row.position,
            head,
            residual.streams(),
            snapshot,
        )
    }
    /// The finite last-layer residual of row `index` as an owned witness of the row.
    fn verification_witness(&self, index: usize, residual: &InjectedResidual) -> Result<ChunkRowResidual> {
        let row = &self.rows[index];
        let mut streams = Vec::new();
        streams.try_reserve_exact(residual.streams().len()).map_err(|_| Error::InputAllocation)?;
        streams.extend_from_slice(residual.streams());
        Ok(ChunkRowResidual {
            binding: self.session.binding.clone(),
            chunk: self.chunk.clone(),
            origin: self.origin.clone(),
            token: row.token,
            position: row.position,
            known_next: self.rows.get(index + 1).map(|r| r.token),
            streams: Rc::new(streams.into_boxed_slice()),
        })
    }
    /// The last-layer residual belongs to row `index` of this session and holds finite streams.
    fn check_row_residual(&self, index: usize, residual: &InjectedResidual) -> Result<()> {
        let row = &self.rows[index];
        let (layers, width) = (self.session.binding.layers(), self.session.binding.dims().hc_width());
        residual.validate_origin(&self.session.binding, GrRole::Ffn(layers - 1))?;
        let last = LayerId::new(u64::from(layers - 1), self.session.binding.layer_dimension())?;
        residual.identity().validate(row.token, row.position, last)?;
        if residual.streams().len() != width || residual.streams().iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
    fn verify_row(
        &mut self,
        index: usize,
        residual: &Option<InjectedResidual>,
        execute_head: &mut impl FnMut(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        let _ = &self.rows[index];
        let residual = residual.as_ref().ok_or(Error::Unsupported(Stage::Executor))?;
        self.check_row_residual(index, residual)?;
        let head = self.verification_head(index, residual, execute_head)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        self.observe_verification_row(index, head, residual)?;
        let witness = self.verification_witness(index, residual)?;
        self.witnesses.push(witness);
        self.verification.as_mut().ok_or(Error::IdentityMismatch)?.states[index].head = Some(head);
        Ok(())
    }
    pub(in super::super) fn finish_mtp_verification_inner(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: &mut impl FnMut(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        self.check()?;
        self.check_mtp_finishable(residuals)?;
        for (index, residual) in residuals.iter().enumerate() {
            self.verify_row(index, residual, execute_head)?;
        }
        self.output = self.verification.as_ref().and_then(|j| j.states.last()).and_then(|s| s.head);
        self.finished = true;
        self.validate_publish()?;
        Ok(())
    }
}
/// The journaled prefix state of row `index`.
fn journal_state(verification: &Option<VerificationJournal>, index: usize) -> Result<&PrefixState> {
    verification.as_ref().ok_or(Error::IdentityMismatch)?.states.get(index).ok_or(Error::IdentityMismatch)
}
/// The journaled prefix state of row `index`, for recording.
fn journal_state_mut(verification: &mut Option<VerificationJournal>, index: usize) -> Result<&mut PrefixState> {
    verification.as_mut().ok_or(Error::IdentityMismatch)?.states.get_mut(index).ok_or(Error::IdentityMismatch)
}
