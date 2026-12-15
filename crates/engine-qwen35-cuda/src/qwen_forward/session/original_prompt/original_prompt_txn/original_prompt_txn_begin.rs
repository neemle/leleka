//! Start of an Original prompt transaction: checks of the session, window and vocabulary, its queries (origin,
//! positions, full prompt length, row keys) and the staging of input rows with the true token predecessors.

use super::{
    Cell, Context, DevicePhase, Dimension, Error, GrRole, InputReady, LayerId, ModelBinding, OriginalPromptInput,
    OriginalPromptPhase, OriginalPromptRowKey, OriginalPromptTxn, Position, QwenSession, QwenStepTxn, Rc, RefCell,
    Result, STATE_CAPACITY, TargetStepOrigin, TokenId,
};

impl<'session, 'driver> OriginalPromptTxn<'session, 'driver> {
    pub(in crate::qwen_forward) fn begin(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        source: &Rc<OriginalPromptInput>,
        count: usize,
    ) -> Result<Self> {
        let origin = session.target_origin()?;
        if session.state_lag.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let tokens = source.window(binding, session.next_position, count)?;
        check_prompt_session(session, binding, tokens.len())?;
        let end = prompt_end(session, binding, tokens)?;
        let owned = owned_tokens(tokens)?;
        let phase = Rc::new(OriginalPromptPhase::start(session, binding, (source, origin), (tokens.len(), end)));
        Ok(Self {
            predecessors: session.predecessors,
            next_ple: RefCell::new(None),
            ple_prior: RefCell::new(None),
            gdn_priors: RefCell::new(std::array::from_fn(|_| None)),
            next_gdn: RefCell::new(std::array::from_fn(|_| None)),
            next_qsa: RefCell::new(std::array::from_fn(|_| None)),
            gdn_completed: Cell::new(0),
            qsa_completed: Cell::new(0),
            session,
            phase,
            tokens: owned,
            inputs: reserved(tokens.len())?,
        })
    }
    pub(in super::super) fn check(&self) -> Result<()> {
        self.phase.origin.validate(self.session)?;
        if self.phase.failed.get() {
            return Err(Error::IdentityMismatch);
        }
        if self.session.mtp_context()?.is_poisoned() {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn original_session(&self) -> &QwenSession<'driver> {
        self.session
    }
    pub(in crate::qwen_forward) fn origin(&self) -> &TargetStepOrigin {
        &self.phase.origin
    }
    pub(in crate::qwen_forward) fn len(&self) -> usize {
        self.tokens.len()
    }
    pub(in crate::qwen_forward) fn start_position(&self) -> u64 {
        self.phase.first
    }
    pub(in crate::qwen_forward) fn end_position(&self) -> u64 {
        self.phase.end
    }
    pub(in crate::qwen_forward) fn known_prompt_next(&self) -> Result<Option<TokenId>> {
        self.check()?;
        let first = usize::try_from(self.phase.first).map_err(|_| Error::Overflow)?;
        let end = usize::try_from(self.phase.end).map_err(|_| Error::Overflow)?;
        if !self.phase.source.binding.matches(&self.session.binding)
            || self.phase.source.tokens.get(first..end) != Some(self.tokens.as_slice())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(self.phase.source.tokens.get(end).copied())
    }
    /// Whole immutable request length, not the current prefill chunk end.
    /// Original MTP cutoff depends on this authentic full prompt owner.
    pub(in crate::qwen_forward) fn full_prompt_length(&self) -> Result<usize> {
        self.known_prompt_next()?;
        Ok(self.phase.source.tokens.len())
    }
    pub(in crate::qwen_forward) fn phase(&self) -> Rc<OriginalPromptPhase> {
        Rc::clone(&self.phase)
    }
    pub(in crate::qwen_forward) fn context(&self) -> Result<&Context<'driver>> {
        self.check()?;
        self.session.mtp_context()
    }
    pub(in crate::qwen_forward) fn input(&self, index: usize) -> Result<Rc<InputReady>> {
        self.check()?;
        self.inputs.get(index).map(Rc::clone).ok_or(Error::IdentityMismatch)
    }
    pub(in crate::qwen_forward) fn row_key(&self, index: usize) -> Result<OriginalPromptRowKey> {
        self.check()?;
        let input = self.inputs.get(index).ok_or(Error::IdentityMismatch)?;
        Ok(OriginalPromptRowKey {
            phase: Rc::clone(&self.phase),
            index,
            token: input.token(),
            position: input.position(),
        })
    }
    pub(in crate::qwen_forward) fn source_key(
        &self,
        index: usize,
        input: &Rc<InputReady>,
        context: &Context<'_>,
    ) -> Result<OriginalPromptRowKey> {
        self.check()?;
        if !std::ptr::eq(context, self.session.mtp_context()?)
            || self.inputs.len() != self.tokens.len()
            || self.inputs.get(index).is_none_or(|actual| !Rc::ptr_eq(actual, input))
        {
            return Err(Error::IdentityMismatch);
        }
        let key = self.row_key(index)?;
        key.validate_initial(&self.session.binding, input)?;
        Ok(key)
    }
    /// The stage view of the next input row: this transaction's rolling predecessors over the session's priors.
    fn input_view(&self, position: Position) -> QwenSession<'driver> {
        QwenSession {
            binding: self.session.binding.clone(),
            owner: Rc::clone(&self.session.owner),
            owner_thread: self.session.owner_thread,
            predecessors: self.predecessors,
            next_position: position.get(),
            cuda: self.session.cuda.clone(),
            checkpoint_generation: self.session.checkpoint_generation,
            cuda_failed: false,
            layer_count: self.session.layer_count,
            ple_required: self.session.ple_required,
            ple_owner: self.session.ple_owner.clone(),
            ple_state: self.session.ple_state.clone(),
            gdn_layers: self.session.gdn_layers,
            gdn_owner: self.session.gdn_owner.clone(),
            gdn_states: self.session.gdn_states.clone(),
            qsa_layers: self.session.qsa_layers,
            qsa_owner: self.session.qsa_owner.clone(),
            qsa_states: self.session.qsa_states.clone(),
            state_lag: None,
            resident_qsa_states: self.session.resident_qsa_states.clone(),
        }
    }
    /// Actual initial input transactions only. No intermediate layer/history
    /// is constructed by this view; each next row uses true token predecessors.
    pub(in crate::qwen_forward) fn stage_input(
        &mut self,
        execute: impl FnOnce(&mut QwenStepTxn<'_, 'driver>) -> Result<InputReady>,
    ) -> Result<()> {
        self.check()?;
        if self.phase.phase.get() != DevicePhase::Staging || self.inputs.len() >= self.tokens.len() {
            return Err(Error::IdentityMismatch);
        }
        let index = self.inputs.len();
        let token = self.tokens[index];
        let position = Position::new(self.phase.first + index as u64, self.session.binding.position_dimension())?;
        let mut view = self.input_view(position);
        let operation = (|| {
            let mut step = view.begin(token, position)?;
            let input = execute(&mut step)?;
            step.stage_input(input)
        })();
        let input = operation.inspect_err(|error| {
            self.phase.failed.set(true);
            self.session.note_mtp_failure(error);
        })?;
        self.inputs.push(input);
        self.predecessors = [self.predecessors[1], token.get() as i32];
        Ok(())
    }
    pub(in crate::qwen_forward) fn validate_phase(&self, role: GrRole, read: bool) -> Result<()> {
        self.check()?;
        if self.inputs.len() != self.tokens.len() {
            return Err(Error::IdentityMismatch);
        }
        self.phase.validate_role(&self.session.binding, role, read)
    }
    pub(in crate::qwen_forward) fn validate_final(
        &self,
        completed: &super::super::super::super::prompt_device_rows::PromptDeviceFinal,
    ) -> Result<()> {
        self.check()?;
        completed.validate(self.phase.as_ref(), &self.session.binding)?;
        if self.phase.phase.get() != DevicePhase::Final
            || self.tokens.last() != Some(&completed.token())
            || completed.position().get().checked_add(1) != Some(self.phase.end)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
/// A fresh Vec with room for `count` elements, or an input allocation error.
fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    Ok(values)
}
/// An owned copy of the prompt window tokens.
fn owned_tokens(tokens: &[TokenId]) -> Result<Vec<TokenId>> {
    let mut owned = reserved(tokens.len())?;
    owned.extend_from_slice(tokens);
    Ok(owned)
}
/// One QSA slot holds a resident witness valid at the session position and no non-resident state.
fn check_prompt_slot(session: &QwenSession<'_>, binding: &ModelBinding, slot: usize) -> Result<()> {
    let layer = LayerId::new(slot as u64, session.binding.layer_dimension())?;
    session.resident_qsa_states[slot].as_ref().ok_or(Error::IdentityMismatch)?.validate_for_session(
        binding,
        session,
        layer,
        session.next_position,
    )?;
    if session.qsa_states[slot].is_some() {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
/// The window length or the binding does not fit a bound device session of the model's layers.
fn prompt_session_off(session: &QwenSession<'_>, binding: &ModelBinding, count: usize) -> bool {
    !(1..=8192).contains(&count)
        || !session.binding.matches(&binding.identity())
        || session.layer_count != binding.layer_count()
        || session.cuda.is_none()
}
/// The session is a bound device session of the model's layers, every QSA slot holds a resident witness valid at its
/// position (and no non-resident state), and the window length is within the prompt bound.
fn check_prompt_session(session: &QwenSession<'_>, binding: &ModelBinding, count: usize) -> Result<()> {
    for slot in 0..STATE_CAPACITY {
        if session.qsa_layers[slot] {
            check_prompt_slot(session, binding, slot)?;
        } else if session.resident_qsa_states[slot].is_some() {
            return Err(Error::IdentityMismatch);
        }
    }
    if prompt_session_off(session, binding, count) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
/// The end position of the window: one valid position must remain for a sampled token, and every token must be in
/// the vocabulary.
fn prompt_end(session: &QwenSession<'_>, binding: &ModelBinding, tokens: &[TokenId]) -> Result<u64> {
    let end = session.next_position.checked_add(tokens.len() as u64).ok_or(Error::Overflow)?;
    let limit = u64::from(binding.input_constants().serving_context_cells());
    // A subsequent sampled token requires one remaining valid position.
    if end >= limit {
        return Err(Error::InvalidPosition);
    }
    let vocab = Dimension::new(248320)?;
    for token in tokens {
        if *token != TokenId::new(token.get() as u64, vocab)? {
            return Err(Error::InvalidToken);
        }
    }
    Ok(end)
}
impl OriginalPromptPhase {
    /// The staging phase of a window of `rows` rows from the session's position to `end`.
    fn start(
        session: &QwenSession<'_>,
        binding: &ModelBinding,
        (source, origin): (&Rc<OriginalPromptInput>, TargetStepOrigin),
        (rows, end): (usize, u64),
    ) -> Self {
        Self {
            binding: binding.identity(),
            source: Rc::clone(source),
            origin,
            owner: Rc::new(()),
            phase: Cell::new(DevicePhase::Staging),
            ple_required: session.ple_required,
            ple_done: Cell::new(false),
            failed: Cell::new(false),
            rows,
            first: session.next_position,
            end,
        }
    }
}
