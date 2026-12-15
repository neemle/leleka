//! End of a prefill chunk: every layer of every row must be complete, then the output head (or the known next token),
//! one finite residual witness per row, state slots valid at the end position and the joint target and draft
//! publication.

use super::{
    ChunkCommit, ChunkDraftPublication, ChunkRowResidual, Error, GrRole, InjectedResidual, LayerId, Position,
    QwenChunkTxn, QwenStepTxn, Rc, Result, STATE_CAPACITY, Stage, TokenId,
};

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn finish(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        let result = self.finish_inner(residuals, execute_head);
        self.settle_failure(&result);
        result
    }
    /// Every layer of every row is complete and no phase or window is open.
    fn check_finishable(&self, residuals: &[Option<InjectedResidual>]) -> Result<()> {
        if self.finished
            || self.next_layer != self.session.binding.layers()
            || self.next_row != 0
            || self.micro.active.is_some()
            || self.micro.cursor != 0
            || residuals.len() != self.rows.len()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    /// The finite last-layer residual of row `index` as an owned witness of the row.
    fn witness_for(&self, index: usize, residual: &Option<InjectedResidual>) -> Result<ChunkRowResidual> {
        let row = &self.rows[index];
        let residual = residual.as_ref().ok_or(Error::Unsupported(Stage::Executor))?;
        let (layers, width) = (self.session.binding.layers(), self.session.binding.dims().hc_width());
        residual.validate_origin(&self.session.binding, GrRole::Ffn(layers - 1))?;
        let last = LayerId::new(u64::from(layers - 1), self.session.binding.layer_dimension())?;
        residual.identity().validate(row.token, row.position, last)?;
        if row.completed != layers || residual.streams().len() != width {
            return Err(Error::NonFinite);
        }
        if residual.streams().iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut streams = Vec::new();
        streams.try_reserve_exact(width).map_err(|_| Error::InputAllocation)?;
        streams.extend_from_slice(residual.streams());
        Ok(ChunkRowResidual {
            binding: self.session.binding.clone(),
            chunk: Rc::clone(&self.chunk),
            origin: self.origin.clone(),
            token: row.token,
            position: row.position,
            known_next: self.rows.get(index + 1).map(|r| r.token).or(self.known_next),
            streams: Rc::new(streams.into_boxed_slice()),
        })
    }
    /// Without a known next token the head runs on the last row and must produce the forward output.
    fn run_head(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        let index = self.rows.len() - 1;
        let mut view = self.stage_view(index)?;
        let row = &self.rows[index];
        let mut step = view.begin(row.token, row.position)?;
        step.input = row.input.clone();
        step.completed_layers = self.session.binding.layers();
        match execute_head(&mut step, residuals[index].as_ref().ok_or(Error::IdentityMismatch)?) {
            Ok(output) if step.forward_output == Some(output) && !step.prefill_finished => {
                self.output = Some(output);
                Ok(())
            }
            Ok(_) => Err(Error::IdentityMismatch),
            Err(error) => {
                self.session.note_mtp_failure(&error);
                Err(error)
            }
        }
    }
    pub(in super::super) fn finish_inner(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        self.check()?;
        self.check_finishable(residuals)?;
        for (index, residual) in residuals.iter().enumerate() {
            let witness = self.witness_for(index, residual)?;
            self.witnesses.push(witness);
        }
        if self.known_next.is_none() {
            self.run_head(residuals, execute_head)?;
        }
        self.finished = true;
        Ok(())
    }
    /// The transaction finished every row and holds one validated witness per row.
    fn check_publishable(&self) -> Result<()> {
        if !self.finished
            || self.micro.active.is_some()
            || self.micro.cursor != 0
            || self.next_layer != self.session.binding.layers()
            || self.next_row != 0
            || self.witnesses.len() != self.rows.len()
            || (self.known_next.is_none() != self.output.is_some())
        {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(())
    }
    /// A GDN slot holds a prior at the end position (or a verified device state); other slots hold none.
    fn validate_gdn_slot(&self, slot: usize, end_position: Position) -> Result<()> {
        if !self.session.gdn_layers[slot] {
            return if self.next_gdn[slot].is_some() { Err(Error::IdentityMismatch) } else { Ok(()) };
        }
        let layer = LayerId::new(slot as u64, self.session.binding.layer_dimension())?;
        if self.device_gdn_lease()?.is_some() {
            return self.validate_verification_state(self.rows.len() - 1).map(|_| ());
        }
        self.next_gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?.validate(
            &self.session.binding,
            &self.session.gdn_owner,
            layer,
            end_position,
        )
    }
    /// A QSA slot holds an index prior at the end position; other slots hold none.
    fn validate_qsa_slot(&self, slot: usize, end_position: Position) -> Result<()> {
        if !self.session.qsa_layers[slot] {
            return if self.next_qsa[slot].is_some() { Err(Error::IdentityMismatch) } else { Ok(()) };
        }
        let layer = LayerId::new(slot as u64, self.session.binding.layer_dimension())?;
        self.next_qsa[slot].as_ref().ok_or(Error::Unsupported(Stage::QsaIndex))?.validate(
            &self.session.binding,
            &self.session.qsa_owner,
            layer,
            end_position,
        )
    }
    /// The rolling PLE prior stands at the end position when the model needs one.
    fn validate_publish_ple(&self, end_position: Position) -> Result<()> {
        if self.session.ple_required {
            self.next_ple.as_ref().ok_or(Error::Unsupported(Stage::Input))?.validate(
                &self.session.binding,
                &self.session.ple_owner,
                end_position,
            )?;
        }
        Ok(())
    }
    pub(in super::super) fn validate_publish(&self) -> Result<()> {
        self.check()?;
        self.check_publishable()?;
        for witness in &self.witnesses {
            self.validate_row(witness)?;
        }
        let end_position = Position::new(self.end, self.session.binding.position_dimension())?;
        self.validate_publish_ple(end_position)?;
        for slot in 0..STATE_CAPACITY {
            self.validate_gdn_slot(slot, end_position)?;
            self.validate_qsa_slot(slot, end_position)?;
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn publish_joint(self, draft: impl ChunkDraftPublication) -> Result<ChunkCommit> {
        if self.verification.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.validate_publish()?;
        draft.validate(&self)?;
        self.session.complete_cuda()?;
        let last = self.rows.last().ok_or(Error::InvalidPosition)?;
        let predecessors = [last.predecessors[1], i32::try_from(last.token.get()).map_err(|_| Error::InvalidToken)?];
        let source = self.witnesses.last().ok_or(Error::IdentityMismatch)?;
        let token = source.token;
        let position = source.position;
        let binding = source.binding.clone();
        let mut streams = Vec::new();
        streams.try_reserve_exact(source.streams.len()).map_err(|_| Error::InputAllocation)?;
        streams.extend_from_slice(source.streams.as_ref());
        let streams = streams.into_boxed_slice();
        // Every fallible operation above. Neither target nor draft is exposed
        // between these infallible assignments in this single-thread owner.
        self.session.ple_state = self.next_ple;
        self.session.gdn_states = self.next_gdn;
        self.session.qsa_states = self.next_qsa;
        self.session.predecessors = predecessors;
        self.session.next_position = self.end;
        draft.publish();
        let origin = super::super::super::checkpoint::committed_origin(self.session);
        Ok(ChunkCommit { binding, token, position, output: self.output, streams, origin })
    }
}
