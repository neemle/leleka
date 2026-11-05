//! Moved out of the parent module by STRA-338: impl QwenChunkTxn (2).

#[allow(unused_imports)]
use super::*;



impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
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
            let prior = self.next_gdn[slot]
                .as_ref()
                .ok_or(Error::Unsupported(Stage::Gdn))?;
            prior.validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
            let state = self
                .verification
                .as_mut()
                .ok_or(Error::IdentityMismatch)?
                .states
                .get_mut(index)
                .ok_or(Error::IdentityMismatch)?;
            if state.gdn[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            state.gdn[slot] = Some(prior.clone());
        } else if self.session.qsa_layers[slot] {
            let prior = self.next_qsa[slot]
                .as_ref()
                .ok_or(Error::Unsupported(Stage::QsaIndex))?;
            prior.validate(&self.session.binding, &self.session.qsa_owner, layer, end)?;
            let state = self
                .verification
                .as_mut()
                .ok_or(Error::IdentityMismatch)?
                .states
                .get_mut(index)
                .ok_or(Error::IdentityMismatch)?;
            if state.qsa[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            state.qsa[slot] = Some(prior.clone());
        } else {
            return Err(Error::InvalidLayer);
        }
        Ok(())
    }
    pub(in super::super::super) fn validate_verification_state(&self, index: usize) -> Result<&PrefixState> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        if row.completed != 48 || self.gdn_chunk.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let end = Position::new(
            row.position.get().checked_add(1).ok_or(Error::Overflow)?,
            crate::qwen_forward::contract::position_dimension(),
        )?;
        let state = self
            .verification
            .as_ref()
            .ok_or(Error::IdentityMismatch)?
            .states
            .get(index)
            .ok_or(Error::IdentityMismatch)?;
        if self.session.ple_required {
            state
                .ple
                .as_ref()
                .ok_or(Error::Unsupported(Stage::Input))?
                .validate(&self.session.binding, &self.session.ple_owner, end)?;
        } else if state.ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        for slot in 0..STATE_CAPACITY {
            let layer = LayerId::new(slot as u64, Dimension::new(48)?)?;
            if self.session.gdn_layers[slot] {
                if let Some(lease)=self.verification.as_ref().and_then(|j|j.device_lease.as_ref()) {
                    state.device_gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?
                        .validate(lease,layer,index,TokenLayer::new(row.token,row.position,layer))?;
                    if let Some(prior)=&state.gdn[slot] {prior.validate(&self.session.binding,&self.session.gdn_owner,layer,end)?;}
                } else {
                state.gdn[slot]
                    .as_ref()
                    .ok_or(Error::Unsupported(Stage::Gdn))?
                    .validate(&self.session.binding, &self.session.gdn_owner, layer, end)?;
                }
            } else if state.gdn[slot].is_some() || state.device_gdn[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            if self.session.qsa_layers[slot] {
                state.qsa[slot]
                    .as_ref()
                    .ok_or(Error::Unsupported(Stage::QsaIndex))?
                    .validate(&self.session.binding, &self.session.qsa_owner, layer, end)?;
            } else if state.qsa[slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(state)
    }

    pub(in crate::qwen_forward) fn finish_mtp_verification(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        mut execute_head: impl FnMut(
            &mut QwenStepTxn<'_, 'driver>,
            &InjectedResidual,
        ) -> Result<TokenId>,
    ) -> Result<()> {
        let result = self.finish_mtp_verification_inner(residuals, &mut execute_head);
        if let Err(error) = &result {
            self.session.note_mtp_failure(error);
            self.aborted = true;
        }
        result
    }
    pub(in super::super) fn finish_mtp_verification_inner(
        &mut self,
        residuals: &[Option<InjectedResidual>],
        execute_head: &mut impl FnMut(
            &mut QwenStepTxn<'_, 'driver>,
            &InjectedResidual,
        ) -> Result<TokenId>,
    ) -> Result<()> {
        self.check()?;
        if self.finished
            || self.known_next.is_some()
            || self
                .verification
                .as_ref()
                .is_none_or(|j| j.states.len() != self.rows.len())
            || self.next_layer != 48
            || self.next_row != 0
            || self.active_micro.is_some()
            || self.micro_cursor != 0
            || residuals.len() != self.rows.len()
            || !self.witnesses.is_empty()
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
            if residual.streams().len() != 10240
                || residual.streams().iter().any(|v| !v.is_finite())
            {
                return Err(Error::NonFinite);
            }
            let state = self.validate_verification_state(index)?;
            let mut view = self.stage_view(index)?;
            // The head view has the actual complete row state, never the full
            // chunk's final state relabelled with an intermediate position.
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
            step.completed_layers = 48;
            let head = execute_head(&mut step, residual)?;
            if step.forward_output != Some(head) || step.prefill_finished {
                return Err(Error::IdentityMismatch);
            }
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if crate::qwen_forward::mtp_decode::batch_gpu::collecting() {
                // Observation of the validated completed journal, never a
                // session/Origin constructor or publication/restore authority.
                let snapshot = super::super::super::super::ResetReplaySnapshot {
                    binding: self.session.binding.clone(),
                    predecessors: [
                        row.predecessors[1],
                        i32::try_from(row.token.get()).map_err(|_| Error::InvalidToken)?,
                    ],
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
                )?;
            }
            let mut streams = Vec::new();
            streams
                .try_reserve_exact(10240)
                .map_err(|_| Error::InputAllocation)?;
            streams.extend_from_slice(residual.streams());
            self.witnesses.push(ChunkRowResidual {
                binding: self.session.binding.clone(),
                chunk: self.chunk.clone(),
                origin: self.origin.clone(),
                token: row.token,
                position: row.position,
                known_next: self.rows.get(index + 1).map(|r| r.token),
                streams: Rc::new(streams.into_boxed_slice()),
            });
            self.verification
                .as_mut()
                .ok_or(Error::IdentityMismatch)?
                .states[index]
                .head = Some(head);
        }
        self.output = self
            .verification
            .as_ref()
            .and_then(|j| j.states.last())
            .and_then(|s| s.head);
        self.finished = true;
        self.validate_publish()?;
        Ok(())
    }
}
