//! Private complete-state journal for a bounded target verification window.
//! No provisional row is a committed TargetStepProduct or an origin.
use super::*;
use crate::qwen_forward::executor::TargetStepProduct;

const HOST_LIMIT: usize = 512 * 1024 * 1024;
pub(super) struct PrefixState {
    ple: Option<PlePrior>,
    gdn: [Option<GdnPrior>; STATE_CAPACITY],
    device_gdn: [Option<Rc<crate::qwen_forward::gdn::verification::VerifiedRow>>; STATE_CAPACITY],
    qsa: [Option<QsaIndexPrior>; STATE_CAPACITY],
    head: Option<TokenId>,
}
pub(super) struct VerificationJournal {
    states: Vec<PrefixState>,
    device_lease: Option<Rc<crate::qwen_forward::gdn::verification::ActiveLease>>,
}

/// Constructor is confined to complete genuine target results and their
/// current source greedy token. A count alone never grants publication.
pub(in crate::qwen_forward) struct VerifiedTargetPrefix {
    chunk: Rc<()>,
    origin: TargetStepOrigin,
    count: usize,
    next: TokenId,
}
impl VerifiedTargetPrefix {
    pub(in crate::qwen_forward) fn count(&self) -> usize {
        self.count
    }
}

// Existing admission already charges one rolling state. Journal references
// retain T-1 additional genuine states, PLE histories and QSA pointer vectors.
fn verification_extra_charge(tokens: usize, end: u64) -> Result<usize> {
    if !(1..=4).contains(&tokens) || end > crate::qwen_forward::contract::serving_cells() {
        return Err(Error::InvalidDimension);
    }
    let extra = tokens - 1;
    let qsa = usize::try_from(end)
        .map_err(|_| Error::Overflow)?
        .checked_mul(12 * 2 * std::mem::size_of::<Rc<()>>())
        .ok_or(Error::Overflow)?;
    let state = (36usize * (786432 + 30720) * 4 + 9 * 10240 * 4)
        .checked_add(qsa)
        .ok_or(Error::Overflow)?;
    extra
        .checked_mul(state)
        .and_then(|n| n.checked_add(tokens * std::mem::size_of::<PrefixState>()))
        .ok_or(Error::Overflow)
}

// Pure decision only; the caller must separately authenticate every actual
// row/state/head and current source before this can mint a prefix capability.
fn greedy_prefix(
    seed: TokenId,
    eos: Option<TokenId>,
    tokens: &[TokenId],
    heads: &[TokenId],
) -> Result<(usize, TokenId)> {
    if !(1..=4).contains(&tokens.len()) || tokens.len() != heads.len() || Some(seed) == eos {
        return Err(Error::IdentityMismatch);
    }
    let mut expected = seed;
    let mut count = 0;
    for (&token, &head) in tokens.iter().zip(heads) {
        if token != expected || Some(expected) == eos {
            break;
        }
        count += 1;
        expected = head;
    }
    if count == 0 {
        return Err(Error::IdentityMismatch);
    }
    Ok((count, expected))
}

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn validate_verification_source(
        binding: &ModelBinding,
        source: &TargetStepProduct,
        eos: Option<TokenId>,
        session: &QwenSession<'driver>,
    ) -> Result<TokenId> {
        let (_, position, _, _) = source.mtp_source(binding, session)?;
        let seed = source.predicted(session)?;
        if !session.binding.matches(&binding.identity())
            || position.get().checked_add(1) != Some(session.next_position)
            || Some(seed) == eos
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(seed)
    }

    pub(in crate::qwen_forward) fn preflight_mtp_verification(
        session: &QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: usize,
        host_remaining: usize,
    ) -> Result<()> {
        session.target_origin()?;
        if !session.binding.matches(&binding.identity()) || session.layer_count != 48 {
            return Err(Error::IdentityMismatch);
        }
        let end = session
            .next_position
            .checked_add(tokens as u64)
            .ok_or(Error::Overflow)?;
        let extra = verification_extra_charge(tokens, end)?;
        let total = host_charge_bounded(tokens, end, 256)?
            .checked_add(extra)
            .ok_or(Error::Overflow)?;
        if end >= u64::from(binding.input_constants().context_length()) || end >= crate::qwen_forward::contract::serving_cells() {
            return Err(Error::InvalidPosition);
        }
        if total > host_remaining.min(HOST_LIMIT) {
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    pub(in crate::qwen_forward) fn begin_mtp_verification(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        host_remaining: usize,
    ) -> Result<Self> {
        Self::preflight_mtp_verification(session, binding, tokens.len(), host_remaining)?;
        let end = session
            .next_position
            .checked_add(tokens.len() as u64)
            .ok_or(Error::Overflow)?;
        let extra = verification_extra_charge(tokens.len(), end)?;
        let available = host_remaining
            .min(HOST_LIMIT)
            .checked_sub(extra)
            .ok_or(Error::InputAllocation)?;
        // Both charges are admitted before rows, pointer journals or numeric
        // producers allocate. This preserves the old admission and VRAM cap.
        let mut txn = Self::begin_windowed256(session, binding, tokens, None, available)?;
        let mut states = Vec::new();
        states
            .try_reserve_exact(tokens.len())
            .map_err(|_| Error::InputAllocation)?;
        states.resize_with(tokens.len(), || PrefixState {
            ple: None,
            gdn: std::array::from_fn(|_| None),
            device_gdn: std::array::from_fn(|_| None),
            qsa: std::array::from_fn(|_| None),
            head: None,
        });
        txn.verification = Some(VerificationJournal { states, device_lease: None });
        Ok(txn)
    }

    pub(in crate::qwen_forward) fn enable_device_gdn_verification(&mut self,binding:&ModelBinding,cache:&crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,host_remaining:usize)->Result<()> {
        self.check()?;self.origin.validate(self.session)?;
        let context=self.session.mtp_context()?;
        let Some(workspace)=cache.gdn_verification_workspace(binding,context)? else{return Ok(());};
        let metadata=workspace.try_borrow().map_err(|_|Error::IdentityMismatch)?.metadata_bytes()?;
        let charged=host_charge_bounded(self.rows.len(),self.end,256)?
            .checked_add(verification_extra_charge(self.rows.len(),self.end)?).and_then(|n|n.checked_add(metadata)).ok_or(Error::Overflow)?;
        if charged>host_remaining.min(HOST_LIMIT){return Err(Error::InputAllocation);}
        let journal=self.verification.as_mut().ok_or(Error::IdentityMismatch)?;
        if journal.device_lease.is_some() || self.rows.len()>3 || self.next_layer!=0 || self.next_row!=0 {return Err(Error::IdentityMismatch);}
        let lease=workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?.begin(&self.session.binding,&self.origin,&self.chunk,self.rows.len())?;
        journal.device_lease=Some(lease);Ok(())
    }
    pub(in crate::qwen_forward) fn device_gdn_lease(&self)->Result<Option<Rc<crate::qwen_forward::gdn::verification::ActiveLease>>>{
        let lease=self.verification.as_ref().and_then(|j|j.device_lease.as_ref());
        if lease.is_none(){return Ok(None);}
        self.check()?;self.origin.validate(self.session)?;
        if let Some(lease)=lease{lease.validate(&self.session.binding,&self.origin,&self.chunk,self.rows.len())?;}
        Ok(lease.cloned())
    }
    pub(super) fn record_device_gdn(&mut self,index:usize,layer:LayerId,proof:Rc<crate::qwen_forward::gdn::verification::VerifiedRow>)->Result<()> {
        let lease=self.device_gdn_lease()?.ok_or(Error::IdentityMismatch)?;
        let row=self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        proof.validate(&lease,layer,index,TokenLayer::new(row.token,row.position,layer))?;
        let state=self.verification.as_mut().ok_or(Error::IdentityMismatch)?.states.get_mut(index).ok_or(Error::IdentityMismatch)?;
        if state.gdn[layer.get() as usize].is_some() || state.device_gdn[layer.get() as usize].is_some(){return Err(Error::IdentityMismatch);}
        state.device_gdn[layer.get() as usize]=Some(proof);Ok(())
    }
    fn replay_device_prefix(&self,binding:&ModelBinding,cache:&crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,count:usize,mut cancelled:impl FnMut()->bool)->Result<[Option<GdnPrior>;STATE_CAPACITY]>{
        let lease=self.device_gdn_lease()?.ok_or(Error::IdentityMismatch)?;
        if count==0 || count>self.rows.len(){return Err(Error::IdentityMismatch);}
        let workspace=cache.gdn_verification_workspace(binding,self.session.mtp_context()?)?.ok_or(Error::IdentityMismatch)?;
        let mut sealed=std::array::from_fn(|_|None);
        for (slot,output) in sealed.iter_mut().enumerate(){
            if !self.session.gdn_layers[slot]{continue;}
            if cancelled(){return Err(Error::Unsupported(Stage::Executor));}
            self.origin.validate(self.session)?;
            let layer=LayerId::new(slot as u64,Dimension::new(48)?)?;
            let mut proofs=Vec::new();proofs.try_reserve_exact(count).map_err(|_|Error::InputAllocation)?;
            for index in 0..count {
                let state=self.validate_verification_state(index)?;
                let proof=state.device_gdn[slot].as_ref().ok_or(Error::IdentityMismatch)?;
                let actual=&self.rows[index];proof.validate(&lease,layer,index,TokenLayer::new(actual.token,actual.position,layer))?;
                proofs.push(proof.clone());
            }
            let prior=workspace.try_borrow_mut().map_err(|_|Error::IdentityMismatch)?.replay(&lease,&proofs,&mut cancelled)?;
            prior.validate(&self.session.binding,&self.session.gdn_owner,layer,Position::new(self.start_position().checked_add(count as u64).ok_or(Error::Overflow)?,crate::qwen_forward::contract::position_dimension())?)?;
            *output=Some(prior);
        }
        if cancelled(){return Err(Error::Unsupported(Stage::Executor));}
        self.origin.validate(self.session)?;Ok(sealed)
    }
    pub(in crate::qwen_forward) fn seal_device_gdn_prefix(&mut self,binding:&ModelBinding,cache:&crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,prefix:&VerifiedTargetPrefix,cancelled:impl FnMut()->bool)->Result<()> {
        self.validate_verified_prefix(prefix)?;
        if self.device_gdn_lease()?.is_none(){return Ok(());}
        // Stage ALL36 actual replayed canonical priors before either owner mutation.
        let sealed=self.replay_device_prefix(binding,cache,prefix.count,cancelled)?;
        self.verification.as_mut().ok_or(Error::IdentityMismatch)?.states[prefix.count-1].gdn=sealed;Ok(())
    }
    #[cfg(all(test,any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn materialize_device_gdn_observer(&mut self,binding:&ModelBinding,cache:&crate::qwen_forward::dense_weight_cache::DenseWeightCache<'_>,mut cancelled:impl FnMut()->bool)->Result<()> {
        if self.device_gdn_lease()?.is_none() || !crate::qwen_forward::mtp_decode::batch_gpu::collecting(){return Ok(());}
        for count in 1..=self.rows.len(){
            let sealed=self.replay_device_prefix(binding,cache,count,&mut cancelled)?;
            self.verification.as_mut().ok_or(Error::IdentityMismatch)?.states[count-1].gdn=sealed;
        }
        Ok(())
    }
    fn verification_row_position(&self, index: usize, position: Position) -> Result<Position> {
        self.check()?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        if row.position != position || self.gdn_chunk.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Position::new(
            position.get().checked_add(1).ok_or(Error::Overflow)?,
            crate::qwen_forward::contract::position_dimension(),
        )
    }
    // PLE completes before this layer's GDN recurrence consumes its rows.
    // Its genuine next prior may be journaled without claiming a GDN prior.
    fn verification_ple_row_position(&self, index: usize, position: Position) -> Result<Position> {
        let Some(journal) = self.gdn_chunk.as_ref() else {
            return self.verification_row_position(index, position);
        };
        let (first, end) = self.phase_span()?;
        let row = self.rows.get(index).ok_or(Error::IdentityMismatch)?;
        let start = &journal.start.0;
        journal.start.validate_binding(&self.session.binding)?;
        if !Rc::ptr_eq(&start.chunk, &self.chunk)
            || start.layer.get() != 1
            || self.next_layer != 1
            || start.count != self.rows.len()
            || start.end != self.end
            || self.rows.first().is_none_or(|row| row.position != start.first)
            || start.first.get().checked_add(index as u64) != Some(position.get())
            || row.position != position
            || row.completed != 1
            || index < first
            || index >= end
            || self.next_row != first
            || self.attention_layer != Some(start.layer)
            || self.attention_next != index
            || self.batch_layer.is_some()
            || self.attention_authorized.is_some()
            || journal.accepted != first
        {
            return Err(Error::IdentityMismatch);
        }
        start.prior.validate(&self.session.binding, &self.session.gdn_owner,
            start.layer, start.first)?;
        Position::new(position.get().checked_add(1).ok_or(Error::Overflow)?,
            crate::qwen_forward::contract::position_dimension())
    }
    pub(super) fn record_verification_ple(
        &mut self,
        index: usize,
        position: Position,
    ) -> Result<()> {
        if self.verification.is_none() {
            return Ok(());
        }
        let end = self.verification_ple_row_position(index, position)?;
        let prior = self
            .next_ple
            .as_ref()
            .ok_or(Error::Unsupported(Stage::Input))?;
        prior.validate(&self.session.binding, &self.session.ple_owner, end)?;
        let journal = self.verification.as_mut().ok_or(Error::IdentityMismatch)?;
        let state = journal
            .states
            .get_mut(index)
            .ok_or(Error::IdentityMismatch)?;
        if state.ple.is_some() {
            return Err(Error::IdentityMismatch);
        }
        state.ple = Some(prior.clone());
        Ok(())
    }
    pub(super) fn record_verification_prior(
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
    pub(super) fn validate_verification_state(&self, index: usize) -> Result<&PrefixState> {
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
    fn finish_mtp_verification_inner(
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
                let snapshot = super::super::ResetReplaySnapshot {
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

    pub(in crate::qwen_forward) fn select_verified_prefix(
        &self,
        binding: &ModelBinding,
        source: &TargetStepProduct,
        eos: Option<TokenId>,
    ) -> Result<VerifiedTargetPrefix> {
        self.validate_publish()?;
        if !(1..=4).contains(&self.rows.len()) {
            return Err(Error::InvalidDimension);
        }
        let (_, position, _, source_origin) = source.mtp_source(binding, self.session)?;
        if !self.session.binding.matches(&binding.identity())
            || !source_origin.same_prefix(&self.origin)
            || position.get().checked_add(1) != Some(self.start_position())
        {
            return Err(Error::IdentityMismatch);
        }
        let seed = source.predicted(self.session)?;
        let mut tokens = [seed; 4];
        let mut heads = [seed; 4];
        // Every row is genuine and complete, including a rejected tail.
        for index in 0..self.rows.len() {
            tokens[index] = self.rows[index].token;
            heads[index] = self
                .validate_verification_state(index)?
                .head
                .ok_or(Error::Unsupported(Stage::Output))?;
        }
        let (count, expected) = greedy_prefix(
            seed,
            eos,
            &tokens[..self.rows.len()],
            &heads[..self.rows.len()],
        )?;
        Ok(VerifiedTargetPrefix {
            chunk: self.chunk.clone(),
            origin: self.origin.clone(),
            count,
            next: expected,
        })
    }

    pub(in crate::qwen_forward) fn validate_verified_prefix(
        &self,
        prefix: &VerifiedTargetPrefix,
    ) -> Result<()> {
        self.validate_publish()?;
        if !Rc::ptr_eq(&prefix.chunk, &self.chunk)
            || !prefix.origin.same_prefix(&self.origin)
            || prefix.count == 0
            || prefix.count > self.rows.len()
        {
            return Err(Error::IdentityMismatch);
        }
        prefix.origin.validate(self.session)?;
        for index in 0..self.rows.len() {
            self.validate_verification_state(index)?
                .head
                .ok_or(Error::Unsupported(Stage::Output))?;
        }
        if self.validate_verification_state(prefix.count - 1)?.head != Some(prefix.next) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }

    pub(in crate::qwen_forward) fn publish_verified_joint(
        mut self,
        prefix: VerifiedTargetPrefix,
        draft: impl VerifiedDraftPublication,
    ) -> Result<ChunkCommit> {
        self.validate_verified_prefix(&prefix)?;
        draft.validate(&self, &prefix)?;
        self.session.complete_cuda()?;
        let row = &self.rows[prefix.count - 1];
        let source = &self.witnesses[prefix.count - 1];
        let predecessors = [
            row.predecessors[1],
            i32::try_from(row.token.get()).map_err(|_| Error::InvalidToken)?,
        ];
        let end = row.position.get().checked_add(1).ok_or(Error::Overflow)?;
        let mut streams = Vec::new();
        streams
            .try_reserve_exact(10240)
            .map_err(|_| Error::InputAllocation)?;
        streams.extend_from_slice(source.streams.as_ref());
        let streams = streams.into_boxed_slice();
        let binding = source.binding.clone();
        let token = row.token;
        let position = row.position;
        let journal = self.verification.take().ok_or(Error::IdentityMismatch)?;
        let state = journal
            .states
            .into_iter()
            .nth(prefix.count - 1)
            .ok_or(Error::IdentityMismatch)?;
        if journal.device_lease.is_some() {
            let end_position=Position::new(end,crate::qwen_forward::contract::position_dimension())?;
            for slot in 0..STATE_CAPACITY {if self.session.gdn_layers[slot] {
                state.gdn[slot].as_ref().ok_or(Error::Unsupported(Stage::Gdn))?
                    .validate(&self.session.binding,&self.session.gdn_owner,LayerId::new(slot as u64,Dimension::new(48)?)?,end_position)?;
            }}
        }
        // All fallible work precedes either owner mutation. Rejected tail
        // states and row witnesses are dropped; no epoch or position rewind.
        self.session.ple_state = state.ple;
        self.session.gdn_states = state.gdn;
        self.session.qsa_states = state.qsa;
        self.session.predecessors = predecessors;
        self.session.next_position = end;
        draft.publish();
        let origin = super::super::checkpoint::committed_origin(self.session);
        Ok(ChunkCommit {
            binding,
            token,
            position,
            output: Some(prefix.next),
            streams,
            origin,
        })
    }
}

pub(in crate::qwen_forward) trait VerifiedDraftPublication {
    fn validate(&self, txn: &QwenChunkTxn<'_, '_>, prefix: &VerifiedTargetPrefix) -> Result<()>;
    fn publish(self);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn token(value: u64) -> TokenId {
        TokenId::new(value, Dimension::new(248320).unwrap()).unwrap()
    }
    #[test]
    fn real_head_decision_stops_at_first_rejection_or_eos() {
        let ids = [token(10), token(11), token(12)];
        let heads = [token(11), token(12), token(13)];
        let eos_token = token(2);
        let eos = Some(eos_token);
        assert_eq!(
            greedy_prefix(ids[0], None, &ids, &heads),
            Ok((3, token(13)))
        );
        assert_eq!(
            greedy_prefix(
                ids[0],
                None,
                &[ids[0], ids[1], eos_token],
                &[ids[1], eos_token, token(13)]
            ),
            Ok((3, token(13)))
        );
        assert_eq!(greedy_prefix(ids[0], eos, &ids, &heads), Ok((3, token(13))));
        assert_eq!(
            greedy_prefix(ids[0], eos, &[ids[0], token(99), ids[2]], &heads),
            Ok((1, token(11)))
        );
        assert_eq!(
            greedy_prefix(ids[0], eos, &[ids[0], ids[1], token(99)], &heads),
            Ok((2, token(12)))
        );
        assert_eq!(
            greedy_prefix(ids[0], eos, &ids, &[eos_token, ids[2], token(13)]),
            Ok((1, eos_token))
        );
        assert_eq!(
            greedy_prefix(ids[0], eos, &[token(99)], &heads[..1]),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            greedy_prefix(eos_token, eos, &ids, &heads),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(
            greedy_prefix(ids[0], eos, &ids, &heads[..2]),
            Err(Error::IdentityMismatch)
        );
    }
    #[test]
    fn complete_journal_charge_preserves_512_mib_refusal() {
        assert_eq!(
            verification_extra_charge(0, 1),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            verification_extra_charge(5, 5),
            Err(Error::InvalidDimension)
        );
        assert_eq!(
            verification_extra_charge(2, 262145),
            Err(Error::InvalidDimension)
        );
        for rows in [2, 3] {
            let charge = host_charge_bounded(rows, rows as u64, 256).unwrap()
                + verification_extra_charge(rows, rows as u64).unwrap();
            assert!(charge < HOST_LIMIT);
        }
        let four =
            host_charge_bounded(4, 4, 256).unwrap() + verification_extra_charge(4, 4).unwrap();
        assert!(four > HOST_LIMIT);
        assert!(
            verification_extra_charge(3, 190000).unwrap()
                > verification_extra_charge(3, 3).unwrap()
        );
    }

    // This tests private session/phase admission, NOT a ModelBinding, CUDA
    // numerical producer, completed model row, or a joint-commit certificate.
    fn ple_gdn_fixture<'a>(session: &'a mut QwenSession<'static>) -> QwenChunkTxn<'a, 'static> {
        session.layer_count = 48;
        session.ple_required = true;
        session.gdn_layers[1] = true;
        let binding = session.binding.clone();
        let origin = session.target_origin().unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        let input = crate::qwen_forward::input::InputReady::test_fixture(token(3), position, binding);
        QwenChunkTxn {
            verification: Some(VerificationJournal {
                states: vec![PrefixState { ple: None, gdn: std::array::from_fn(|_| None),
                    device_gdn: std::array::from_fn(|_| None),
                    qsa: std::array::from_fn(|_| None), head: None }], device_lease: None,
            }),
            next_ple: None, next_gdn: std::array::from_fn(|_| None), gdn_chunk: None,
            next_qsa: std::array::from_fn(|_| None), session, origin, chunk: Rc::new(()),
            rows: vec![Row { token: token(3), position, predecessors: [-1, -1],
                input: Some(Rc::new(input)), completed: 1 }],
            witnesses: Vec::new(), next_layer: 1, next_row: 0, batch_layer: None,
            batch_rows: Vec::new(), batch_completed: 0, attention_layer: None,
            attention_next: 0, attention_sources: Vec::new(), attention_authorized: None,
            known_next: None, output: None, finished: false, aborted: false, end: 1,
            windowed: true, micro_cursor: 0, active_micro: None,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_micro_width: 64,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_window_journal: Vec::new(),
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            test_partial_words: 0,
        }
    }
    #[test]
    fn ple_journal_admits_only_current_layer_one_gdn_attention_phase() {
        use crate::model_binding::qwen4exp_input::BindingIdentity;
        use crate::qwen_forward::input::{PleOwner, PlePending};
        let layer = LayerId::new(1, Dimension::new(48).unwrap()).unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        for refusal in 0..16 {
            let mut session = QwenSession::test_session(BindingIdentity::test_identity());
            let mut txn = ple_gdn_fixture(&mut session);
            // Production constructors mint this actual session's anchor/window.
            let start = txn.begin_gdn_chunk(layer).unwrap();
            let window = txn.open_micro_window(layer).unwrap();
            txn.attention_layer = Some(layer);
            let prior = PlePrior::zero(txn.session.binding.clone(), &txn.session.ple_owner).unwrap();
            let pending = PlePending::test_next(&prior,
                &TokenLayer::new(token(3), position, layer)).unwrap();
            pending.validate(&prior, TokenLayer::new(token(3), position, layer)).unwrap();
            let next = pending.into_prior();
            txn.next_ple = Some(next.clone());
            // Original blanket guard still refuses host GDN prior publication.
            assert_eq!(txn.verification_row_position(0, position), Err(Error::IdentityMismatch));
            assert_eq!(txn.record_verification_prior(0, layer, position), Err(Error::IdentityMismatch));
            assert_eq!(txn.record_verification_ple(0, position), Ok(()));
            assert!(txn.verification.as_ref().unwrap().states[0].ple.as_ref().unwrap().same_state(&next));
            assert!(txn.verification.as_ref().unwrap().states[0].gdn[1].is_none());
            assert_eq!(txn.gdn_chunk.as_ref().unwrap().accepted, 0);
            // Restore the empty private PLE journal slot before each refusal.
            txn.verification.as_mut().unwrap().states[0].ple = None;
            match refusal {
                0 => txn.chunk = Rc::new(()),
                1 | 2 | 3 => {
                    let anchor = &start.0;
                    txn.gdn_chunk.as_mut().unwrap().start = GdnChunkStart(Rc::new(GdnChunkAnchor {
                        binding: anchor.binding.clone(), chunk: anchor.chunk.clone(), prior: anchor.prior.clone(),
                        layer: if refusal == 1 { LayerId::new(0, Dimension::new(48).unwrap()).unwrap() } else { anchor.layer },
                        first: anchor.first, end: if refusal == 2 { 2 } else { anchor.end },
                        count: if refusal == 3 { 2 } else { anchor.count },
                    }));
                }
                4 => txn.attention_layer = None,
                5 => txn.attention_next = 1,
                6 => txn.rows[0].completed = 0,
                7 => txn.next_row = 1,
                8 => txn.gdn_chunk.as_mut().unwrap().accepted = 1,
                9 => txn.rows[0].position = Position::new(1, crate::qwen_forward::contract::position_dimension()).unwrap(),
                10 => {
                    let foreign = PlePrior::zero(txn.session.binding.clone(), &PleOwner::new()).unwrap();
                    txn.next_ple = Some(PlePending::test_next(&foreign,
                        &TokenLayer::new(token(3), position, layer)).unwrap().into_prior());
                }
                11 => txn.aborted = true,
                12 => txn.session.reset().unwrap(),
                13 => txn.active_micro = None,
                14 => txn.batch_layer = Some(layer),
                15 => txn.attention_authorized = Some(0),
                _ => unreachable!(),
            }
            let error = txn.record_verification_ple(0, position).unwrap_err();
            assert!(matches!(error, Error::IdentityMismatch | Error::Unsupported(Stage::Session)));
            assert!(txn.verification.as_ref().unwrap().states[0].ple.is_none());
            assert!(txn.verification.as_ref().unwrap().states[0].gdn[1].is_none());
            drop(window);
        }
        // The absent-GDN path preserves its existing position/owner/slot rules.
        let mut session = QwenSession::test_session(BindingIdentity::test_identity());
        let mut txn = ple_gdn_fixture(&mut session);
        let prior = PlePrior::zero(txn.session.binding.clone(), &txn.session.ple_owner).unwrap();
        txn.next_ple = Some(PlePending::test_next(&prior,
            &TokenLayer::new(token(3), position, layer)).unwrap().into_prior());
        assert_eq!(txn.record_verification_ple(0, position), Ok(()));
        assert_eq!(txn.record_verification_ple(0, position), Err(Error::IdentityMismatch));
    }
}
