//! Admission and start of a prefill chunk transaction: vocabulary, host-byte and device-budget checks, the rows with
//! their two predecessor tokens, and the phase queries. Normal serving caps a chunk at 64 rows; the windowed 256 form
//! is private.

use super::{
    AttentionProgress, BatchProgress, ChunkRowResidual, Dimension, Error, MicroProgress, ModelBinding, Position,
    PromptInit, QwenChunkTxn, QwenSession, Rc, Result, Row, Stage, TargetStepOrigin, TokenId, host_charge,
    host_charge_bounded,
};

/// How a prompt chunk is admitted: the host bytes left for it and whether it takes the private windowed path.
#[derive(Clone, Copy)]
pub(in super::super) struct PromptAdmission {
    pub(in super::super) host_remaining: usize,
    pub(in super::super) is_windowed: bool,
}

impl<'session, 'driver> QwenChunkTxn<'session, 'driver> {
    /// Actual extra simultaneous owners of the selected native prompt PLE
    /// batch. Caller reserves this before begin; default and verification
    /// admission retain their existing exact charge and 512 MiB ceiling.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn native_prefill_host_charge(tokens: usize) -> Result<usize> {
        if !(1..=256).contains(&tokens) {
            return Err(Error::InvalidDimension);
        }
        tokens
            .min(64)
            .checked_mul(409600 + 51200)
            .and_then(|bytes| bytes.checked_add(3_645_440 + 819_200 + 8192))
            // Genuine pooled flatten + end readback bytes/F32 + driver upload
            // staging may coexist; persistent canonical pages stay separately
            // admitted by the model owner. Construction/directory/attention
            // readback temporaries also remain within this request charge.
            .and_then(|bytes| bytes.checked_add(4 * 33_556_992 + 4 * 1024 * 1024))
            // Whole native router/shared host staging, route readback and the
            // complete combined-output bytes/F32/row copies coexist with GR.
            .and_then(|bytes| bytes.checked_add(tokens.min(64) * 50_000 + 8192))
            .ok_or(Error::Overflow)
    }
    pub(in crate::qwen_forward) fn begin(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        host_remaining: usize,
    ) -> Result<Self> {
        Self::begin_bounded(
            session,
            binding,
            tokens,
            known_next,
            PromptAdmission { host_remaining, is_windowed: false },
        )
    }
    /// Private experimental admission. Normal serving's begin still caps64.
    pub(in crate::qwen_forward) fn begin_windowed256(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        host_remaining: usize,
    ) -> Result<Self> {
        let admission = PromptAdmission { host_remaining: host_remaining.min(512 * 1024 * 1024), is_windowed: true };
        Self::begin_bounded(session, binding, tokens, known_next, admission)
    }
    pub(in super::super) fn begin_bounded(
        session: &'session mut QwenSession<'driver>,
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        admission: PromptAdmission,
    ) -> Result<Self> {
        let PromptAdmission { host_remaining, is_windowed: windowed } = admission;
        let origin = prompt_origin(session, binding, tokens.len(), windowed)?;
        let (end, context_bound) = prompt_end(session, binding, tokens.len())?;
        admit_prompt_host(session, tokens, known_next, (end, host_remaining, windowed))?;
        let (rows, witnesses) = prompt_rows(session, tokens, context_bound)?;
        Ok(Self::fresh(session, PromptInit { origin, rows, witnesses }, (known_next, end, windowed)))
    }
    pub(in crate::qwen_forward::session::chunk) fn fresh(
        session: &'session mut QwenSession<'driver>,
        init: PromptInit,
        (known_next, end, windowed): (Option<TokenId>, u64, bool),
    ) -> Self {
        Self {
            verification: None,
            next_ple: session.ple_state.clone(),
            next_gdn: session.gdn_states.clone(),
            gdn_chunk: None,
            next_qsa: session.qsa_states.clone(),
            session,
            origin: init.origin,
            chunk: Rc::new(()),
            rows: init.rows,
            witnesses: init.witnesses,
            next_layer: 0,
            next_row: 0,
            batch: BatchProgress::default(),
            attention: AttentionProgress::default(),
            known_next,
            output: None,
            finished: false,
            aborted: false,
            end,
            windowed,
            micro: MicroProgress::new(),
        }
    }
    pub(in super::super) fn check(&self) -> Result<()> {
        self.origin.validate(self.session)?;
        if self.aborted {
            return Err(Error::Unsupported(Stage::Session));
        }
        Ok(())
    }
    /// Phase belongs to this live transaction's actual verification journal.
    /// Row count, window width and caller policy cannot mint this distinction.
    pub(in crate::qwen_forward) fn is_mtp_verification(&self) -> Result<bool> {
        self.check()?;
        Ok(self.verification.is_some())
    }
    pub(in super::super) fn phase_span(&self) -> Result<(usize, usize)> {
        self.check()?;
        if !self.windowed {
            return Ok((0, self.rows.len()));
        }
        let active = self.micro.active.as_ref().ok_or(Error::IdentityMismatch)?;
        if active.layer.get() != self.next_layer
            || active.first != self.micro.cursor
            || active.end <= active.first
            || active.end - active.first > 64
            || active.end > self.rows.len()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok((active.first, active.end))
    }
    pub(in super::super) fn window_proof(&self) -> Option<Rc<()>> {
        self.micro.active.as_ref().map(|a| Rc::clone(&a.proof))
    }
    pub(in super::super) fn validate_window_proof(&self, proof: &Option<Rc<()>>) -> Result<()> {
        self.phase_span()?;
        match (self.micro.active.as_ref(), proof) {
            (None, None) if !self.windowed => Ok(()),
            (Some(active), Some(proof)) if Rc::ptr_eq(&active.proof, proof) => Ok(()),
            _ => Err(Error::IdentityMismatch),
        }
    }
    /// Closed adapters receive a local kernel column, then obtain its actual
    /// global row from the current transaction's active range.
    pub(in crate::qwen_forward) fn micro_row_index(&self, local: usize) -> Result<usize> {
        let (first, end) = self.phase_span()?;
        let index = first.checked_add(local).ok_or(Error::Overflow)?;
        if index >= end {
            return Err(Error::IdentityMismatch);
        }
        Ok(index)
    }
    pub(in crate::qwen_forward) fn micro_len(&self) -> Result<usize> {
        let (first, end) = self.phase_span()?;
        Ok(end - first)
    }
    pub(in crate::qwen_forward) fn warm_row_limit(&self) -> usize {
        if self.windowed { 256 } else { 64 }
    }
}

/// The step origin of a prompt of `count` tokens, which must fit the bound session (64 rows, 256 windowed).
fn prompt_origin(
    session: &QwenSession<'_>,
    binding: &ModelBinding,
    count: usize,
    windowed: bool,
) -> Result<TargetStepOrigin> {
    let limit = if windowed { 256 } else { 64 };
    let origin = session.target_origin()?;
    let same_model = session.binding.matches(&binding.identity()) && session.layer_count == binding.layer_count();
    if !same_model || count == 0 || count > limit {
        return Err(Error::InvalidDimension);
    }
    Ok(origin)
}
/// The end position of the prompt, which must stay below the served cells (the model context of the binding).
fn prompt_end(session: &QwenSession<'_>, binding: &ModelBinding, count: usize) -> Result<(u64, Dimension)> {
    let end = session.next_position.checked_add(count as u64).ok_or(Error::Overflow)?;
    let context_bound = Dimension::new(u64::from(binding.input_constants().serving_context_cells()))?;
    if end >= u64::from(context_bound.get()) {
        return Err(Error::InvalidPosition);
    }
    Ok((end, context_bound))
}
/// Every token (and the known next one) is inside the 248320-word vocabulary.
fn check_vocab(tokens: &[TokenId], known_next: Option<TokenId>) -> Result<()> {
    let vocab = Dimension::new(248320)?;
    for token in tokens.iter().copied().chain(known_next) {
        if token != TokenId::new(u64::from(token.get()), vocab)? {
            return Err(Error::InvalidToken);
        }
    }
    Ok(())
}
/// Every token is in the vocabulary, the host charge fits what remains, and the device budget keeps its reserve.
fn admit_prompt_host(
    session: &QwenSession<'_>,
    tokens: &[TokenId],
    known_next: Option<TokenId>,
    (end, host_remaining, windowed): (u64, usize, bool),
) -> Result<()> {
    check_vocab(tokens, known_next)?;
    let cells = session.binding.bound_cells();
    let charge = if windowed {
        host_charge_bounded(session.binding.dims(), tokens.len(), end, (256, cells))?
    } else {
        host_charge(session.binding.dims(), tokens.len(), end, cells)?
    };
    if charge > host_remaining {
        return Err(Error::InputAllocation);
    }
    let context = session.mtp_context()?;
    if context.allocated_bytes().checked_add(128 * 1024 * 1024).is_none_or(|n| n > context.budget_bytes()) {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
/// One row per token with its position and the two tokens before it; the witnesses start empty.
fn prompt_rows(
    session: &QwenSession<'_>,
    tokens: &[TokenId],
    context_bound: Dimension,
) -> Result<(Vec<Row>, Vec<ChunkRowResidual>)> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(tokens.len()).map_err(|_| Error::InputAllocation)?;
    let mut witnesses = Vec::new();
    witnesses.try_reserve_exact(tokens.len()).map_err(|_| Error::InputAllocation)?;
    let mut predecessors = session.predecessors;
    for (index, token) in tokens.iter().copied().enumerate() {
        let position = Position::new(session.next_position + index as u64, context_bound)?;
        rows.push(Row { token, position, predecessors, input: None, completed: 0 });
        predecessors = [predecessors[1], i32::try_from(token.get()).map_err(|_| Error::InvalidToken)?];
    }
    Ok((rows, witnesses))
}
