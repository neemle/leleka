//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (9).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {

    pub(in crate::qwen_forward) fn finish(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        let result = self.finish_inner(residuals, execute_head);
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    pub(in super::super) fn finish_inner(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: impl FnOnce(&mut QwenStepTxn<'_, 'driver>, &InjectedResidual) -> Result<TokenId>,
    ) -> Result<()> {
        self.check()?;
        if self.finished
            || self.next_layer != 48
            || self.next_row != 0
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || residuals.len() != self.rows.len()
        {
            return Err(Error::IdentityMismatch);
        }
        for (index, residual) in residuals.iter().enumerate() {
            let row = &self.rows[index];
            let residual = residual
                .as_ref()
                .ok_or(Error::Unsupported(Stage::Executor))?;
            residual.validate_origin(&self.session.binding, GrRole::Ffn(47))?;
            residual.identity().validate(
                row.token,
                row.position,
                LayerId::new(47, Dimension::new(48)?)?,
            )?;
            if row.completed != 48
                || residual.streams().len() != 10240
                || residual.streams().iter().any(|v| !v.is_finite())
            {
                return Err(Error::NonFinite);
            }
            let mut streams = Vec::new();
            streams
                .try_reserve_exact(10240)
                .map_err(|_| Error::InputAllocation)?;
            streams.extend_from_slice(residual.streams());
            self.witnesses.push(ChunkRowResidual {
                binding: self.session.binding.clone(),
                chunk: Rc::clone(&self.chunk),
                origin: self.origin.clone(),
                token: row.token,
                position: row.position,
                known_next: self
                    .rows
                    .get(index + 1)
                    .map(|r| r.token)
                    .or(self.known_next),
                streams: Rc::new(streams.into_boxed_slice()),
            });
        }
        if self.known_next.is_none() {
            let index = self.rows.len() - 1;
            let mut view = self.stage_view(index)?;
            let row = &self.rows[index];
            let mut step = view.begin(row.token, row.position)?;
            step.input = row.input.clone();
            step.completed_layers = 48;
            match execute_head(
                &mut step,
                residuals[index].as_ref().ok_or(Error::IdentityMismatch)?,
            ) {
                Ok(output) if step.forward_output == Some(output) && !step.prefill_finished => {
                    self.output = Some(output)
                }
                Ok(_) => return Err(Error::IdentityMismatch),
                Err(error) => {
                    self.session.note_mtp_failure(&error);
                    return Err(error);
                }
            }
        }
        self.finished = true;
        Ok(())
    }
    pub(in super::super) fn validate_publish(&self) -> Result<()> {
        self.check()?;
        if !self.finished
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || self.next_layer != 48
            || self.next_row != 0
            || self.witnesses.len() != self.rows.len()
            || (self.known_next.is_none() != self.output.is_some())
        {
            return Err(Error::Unsupported(Stage::Executor));
        }
        for witness in &self.witnesses {
            self.validate_row(witness)?;
        }
        let end_position = Position::new(self.end, crate::qwen_forward::contract::position_dimension())?;
        if self.session.ple_required {
            self.next_ple
                .as_ref()
                .ok_or(Error::Unsupported(Stage::Input))?
                .validate(&self.session.binding, &self.session.ple_owner, end_position)?;
        }
        for slot in 0..STATE_CAPACITY {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
            if self.session.gdn_layers[slot] {
                if self.device_gdn_lease()?.is_some() {
                    self.validate_verification_state(self.rows.len()-1)?;
                } else {
                self.next_gdn[slot]
                    .as_ref()
                    .ok_or(Error::Unsupported(Stage::Gdn))?
                    .validate(
                        &self.session.binding,
                        &self.session.gdn_owner,
                        layer,
                        end_position,
                    )?;
                }
            } else if self.next_gdn[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            if self.session.qsa_layers[slot] {
                self.next_qsa[slot]
                    .as_ref()
                    .ok_or(Error::Unsupported(Stage::QsaIndex))?
                    .validate(
                        &self.session.binding,
                        &self.session.qsa_owner,
                        layer,
                        end_position,
                    )?;
            } else if self.next_qsa[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn publish_joint(
        self,
        draft: impl ChunkDraftPublication,
    ) -> Result<ChunkCommit> {
        if self.verification.is_some() {
            return Err(Error::IdentityMismatch);
        }
        self.validate_publish()?;
        draft.validate(&self)?;
        self.session.complete_cuda()?;
        let last = self.rows.last().ok_or(Error::InvalidPosition)?;
        let predecessors = [
            last.predecessors[1],
            i32::try_from(last.token.get()).map_err(|_| Error::InvalidToken)?,
        ];
        let source = self.witnesses.last().ok_or(Error::IdentityMismatch)?;
        let token = source.token;
        let position = source.position;
        let binding = source.binding.clone();
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(10240)
            .map_err(|_| Error::InputAllocation)?;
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
        Ok(ChunkCommit {
            binding,
            token,
            position,
            output: self.output,
            streams,
            origin,
        })
    }
}
