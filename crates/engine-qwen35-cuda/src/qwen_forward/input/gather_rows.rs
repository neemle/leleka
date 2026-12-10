//! The PLE history state of a session: PlePrior (the nine-slot history before a step), PlePending and PleReady (a
//! step in flight), plus the head-major gather of the sixteen PLE rows of one token.
//! Kept apart from input_stage so the history types can be checked and advanced without the input stage's callers.

use super::{
    BindingIdentity, Dimension, Error, GrRole, InjectedResidual, InputBindingError, InputError, LayerId, ModelBinding,
    PleMicroBatchReady, PleMicroInput, PleOwner, PlePending, PlePrior, PleReady, PleState, Position, QwenStepTxn, Rc,
    Result, Stage, TokenLayer, ple_values, ple_zeros,
};
#[cfg(test)]
use super::{InputReady, ResidualStreams, TokenId};

/// The n-gram table the sixteen rows of a token come from: its rows and the values of one row.
#[derive(Clone, Copy, Debug)]
pub(super) struct PleTable {
    pub(super) rows: u64,
    pub(super) width: usize,
}
impl PleTable {
    pub(super) fn of(binding: &ModelBinding) -> Self {
        Self { rows: binding.input_constants().ple_rows(), width: binding.dims().ple_width }
    }
}

pub(super) fn gather_rows(
    rows: &[u64; 16],
    table: PleTable,
    mut read: impl FnMut(u64) -> crate::model_binding::weight_binding::InputResult<Box<[f32]>>,
) -> std::result::Result<Box<[f32]>, InputError> {
    if rows.iter().any(|&row| row >= table.rows) {
        return Err(InputError::Binding(InputBindingError::Range));
    }
    let mut output = Vec::new();
    output.try_reserve_exact(16 * table.width).map_err(|_| InputError::Binding(InputBindingError::Allocation))?;
    for &row in rows {
        let decoded = read(row).map_err(InputError::Binding)?;
        if decoded.len() != table.width {
            return Err(InputError::Validation(Error::InvalidDimension));
        }
        if decoded.iter().any(|v| !v.is_finite()) {
            return Err(InputError::Validation(Error::NonFinite));
        }
        output.extend_from_slice(&decoded);
    }
    // diagnostic (Qwen4 self-consistency runs): zero rows switch the PLE block's contribution off in every path
    if std::env::var_os("LELEKA_Q4_PLE_ZERO").is_some() {
        output.iter_mut().for_each(|value| *value = 0.0);
    }
    Ok(output.into_boxed_slice())
}
pub(in super::super) fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Range => Error::InvalidToken,
        InputBindingError::Geometry | InputBindingError::Metadata => Error::InvalidDimension,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Binding),
    }
}

#[cfg(test)]
impl InputReady {
    pub(in super::super) fn test_fixture(token: TokenId, position: Position, binding: BindingIdentity) -> Self {
        let n = binding.dims().n;
        Self {
            binding,
            token,
            position,
            streams: ResidualStreams { values: vec![0.0; 4 * n].into_boxed_slice() },
            ple: vec![0.0; n].into_boxed_slice(),
            ple_rows: [0; 16],
            deferred: false,
        }
    }
}
impl PleOwner {
    pub(in super::super) fn new() -> Self {
        Self(Rc::new(()))
    }
    pub(super) fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
impl PlePrior {
    /// Host bytes of the history window (prefix-cache accounting).
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        self.0.history.len() * 4
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn oracle_history(&self) -> &[f32] {
        &self.0.history
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn test_reset_replay_numeric_eq(&self, other: &Self) -> bool {
        self.next_position() == other.next_position()
            && self.0.history.len() == other.0.history.len()
            && self.0.history.iter().zip(other.0.history.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn test_reset_replay_payload_bytes(&self) -> Option<usize> {
        self.0.history.len().checked_mul(4)
    }

    pub(in super::super) fn zero(binding: BindingIdentity, owner: &PleOwner) -> Result<Self> {
        let history = ple_zeros(binding.dims().ple_history())?;
        Ok(Self(Rc::new(PleState { binding, owner: owner.clone(), next_position: 0, history })))
    }
    pub(in super::super) fn validate(&self, binding: &BindingIdentity, owner: &PleOwner, pos: Position) -> Result<()> {
        if !self.0.binding.matches(binding) || !self.0.owner.matches(owner) || self.next_position() != pos.get() {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn same_state(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub(in super::super) fn next_position(&self) -> u64 {
        self.0.next_position
    }
    /// The nine-slot PLE history. Read-only: the verifier journal is seeded from it at a request start.
    pub(in crate::qwen_forward) fn history(&self) -> &[f32] {
        &self.0.history
    }
    /// The PLE history after a verifier accepted-prefix commit (`capture_ple_commit` writes the accepted
    /// row's snapshot into the journal's device history; `history` is that buffer read back after the
    /// commit event). The position advances by exactly the accepted row count.
    pub(in crate::qwen_forward) fn from_original_verified(
        prior: &Self,
        rows: usize,
        history: Box<[f32]>,
    ) -> Result<Self> {
        if rows == 0 {
            return Err(Error::InvalidDimension);
        }
        ple_values(&history, prior.0.binding.dims().ple_history())?;
        Ok(Self(Rc::new(PleState {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            next_position: prior.next_position().checked_add(rows as u64).ok_or(Error::Overflow)?,
            history,
        })))
    }
}
impl PlePending {
    pub(super) fn new(prior: &PlePrior, identity: TokenLayer, history: Box<[f32]>) -> Result<Self> {
        if identity.layer().get() != 1 || identity.position().get() != prior.next_position() {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&history, prior.0.binding.dims().ple_history())?;
        Ok(Self {
            prior: prior.clone(),
            identity,
            next: PlePrior(Rc::new(PleState {
                binding: prior.0.binding.clone(),
                owner: prior.0.owner.clone(),
                next_position: prior.next_position().checked_add(1).ok_or(Error::Overflow)?,
                history,
            })),
        })
    }
    pub(in super::super) fn validate(&self, prior: &PlePrior, identity: TokenLayer) -> Result<()> {
        if !self.prior.same_state(prior) || self.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn into_prior(self) -> PlePrior {
        self.next
    }
    #[cfg(test)]
    pub(in super::super) fn test_next(prior: &PlePrior, identity: &TokenLayer) -> Result<Self> {
        Self::new(prior, *identity, ple_zeros(prior.0.binding.dims().ple_history())?)
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl PleMicroBatchReady<'_> {
    pub(in super::super) fn take_ready(
        &mut self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        prior: &PlePrior,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<PleReady> {
        self.admit_ready(binding, residual, prior, txn)?;
        let identity = self.check_ready_source(binding, residual, txn)?;
        let row = self.rows.get_mut(self.next).and_then(Option::take).ok_or(Error::IdentityMismatch)?;
        ple_values(&row.streams, binding.dims().hc_width())?;
        let pending = PlePending::new(prior, identity, row.history)?;
        // This is the genuine completed causal history, not a final history
        // relabelled for an earlier position. Session admits it separately.
        self.prior = pending.next.clone();
        self.next += 1;
        Ok(PleReady { binding: self.binding.clone(), identity, streams: row.streams, pending: Some(pending) })
    }
    pub(in super::super) fn is_consumed(&self) -> bool {
        self.next == self.rows.len() && self.rows.iter().all(Option::is_none)
    }
    fn admit_ready(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        prior: &PlePrior,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<()> {
        if !self.binding.matches(&binding.identity())
            || !self.prior.same_state(prior)
            || !std::ptr::eq(self.context, txn.cuda_context()?)
        {
            return Err(Error::IdentityMismatch);
        }
        txn.validate_binding(&self.binding)?;
        txn.validate_ple_prior(prior)?;
        residual.validate_origin(&self.binding, GrRole::Ffn(0))?;
        let layer0 = LayerId::new(0, Dimension::new(u64::from(binding.layer_count()))?)?;
        residual.identity().validate(txn.token(), txn.position(), layer0)
    }
    // The next source row is bound to the actual input values of this current transaction; returns its identity.
    fn check_ready_source(
        &self,
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<TokenLayer> {
        let source = self.sources.get(self.next).ok_or(Error::IdentityMismatch)?;
        let layer1 = LayerId::new(1, Dimension::new(u64::from(binding.layer_count()))?)?;
        source.identity.validate(txn.token(), txn.position(), layer1)?;
        self.bind_source_to_input(source, residual, txn)?;
        Ok(source.identity)
    }
    fn bind_source_to_input(
        &self,
        source: &PleMicroInput,
        residual: &InjectedResidual,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<()> {
        let input = txn.input()?;
        txn.validate_binding(input.binding_identity())?;
        txn.validate_input(input.token(), input.position())?;
        // Bind the completed product to the actual input values of this
        // current transaction, including a replay/checkpoint boundary.
        if source.embedding.as_ref() != input.ple_embedding()
            || source.streams.as_ref() != residual.streams()
            || !source.binding.matches(&self.binding)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}
impl PleReady {
    pub(in super::super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) || self.identity.layer().get() != 1 {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(in super::super) fn take_pending(&mut self) -> Result<PlePending> {
        self.pending.take().ok_or(Error::IdentityMismatch)
    }
}
