#![allow(dead_code)]

use super::contract::{Dimension, Error, Position, Result, Stage, TokenId};
use super::dense_weight_cache::{DenseWeightCache, PleResident};
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, EMBEDDING_VALUES, InputBindingError, ModelBinding, PLE_ROW_VALUES, VOCABULARY,
};

#[path = "input_hash.rs"]
mod hash;
use super::kar_ple_cache as kar_cache;

pub(super) struct InputReady {
    binding: BindingIdentity,
    token: TokenId,
    position: Position,
    streams: ResidualStreams,
    ple: Box<[f32]>,
    ple_rows: [u64; 16],
    /// The batched prefill stages the row values on the device (`StagedInput`): `streams` and `ple` are empty, and
    /// only the Original prompt path (`PromptDeviceRows::initialize`) may consume such an input.
    deferred: bool,
}

pub(super) struct ResidualStreams {
    values: Box<[f32]>,
}
impl ResidualStreams {
    fn broadcast(embedding: &[f32]) -> Result<Self> {
        if embedding.len() != EMBEDDING_VALUES {
            return Err(Error::InvalidDimension);
        }
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(4 * EMBEDDING_VALUES)
            .map_err(|_| Error::InputAllocation)?;
        for _ in 0..4 {
            values.extend_from_slice(embedding);
        }
        Ok(Self {
            values: values.into_boxed_slice(),
        })
    }
    pub(super) fn values(&self) -> &[f32] {
        &self.values
    }
}
impl InputReady {
    pub(super) fn binding_identity(&self) -> &BindingIdentity {
        &self.binding
    }
    pub(super) fn token(&self) -> TokenId {
        self.token
    }
    pub(super) fn position(&self) -> Position {
        self.position
    }
    pub(super) fn streams(&self) -> &ResidualStreams {
        &self.streams
    }
    pub(super) fn ple_embedding(&self) -> &[f32] {
        &self.ple
    }
    pub(super) fn ple_rows(&self) -> &[u64; 16] {
        &self.ple_rows
    }
    pub(super) fn is_deferred(&self) -> bool {
        self.deferred
    }
}

/// The chunk-wide form of the prompt inputs that `consume_kar_deferred` collects: each distinct token's embedding
/// row once (little-endian f32 bytes), the per-row index into them and the sixteen PLE rows of every position.
/// The device broadcasts the embeddings to the four residual streams and decodes the PLE rows itself.
#[derive(Default)]
pub(super) struct StagedInput {
    unique: std::collections::HashMap<u32, u32>,
    embedding_bytes: Vec<u8>,
    index: Vec<u32>,
    rows: Vec<[u64; 16]>,
}
impl StagedInput {
    pub(super) fn embedding_rows(&self) -> &[u8] {
        &self.embedding_bytes
    }
    pub(super) fn embedding_index(&self) -> &[u32] {
        &self.index
    }
    pub(super) fn ple_rows(&self) -> &[[u64; 16]] {
        &self.rows
    }
    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum InputError {
    Binding(InputBindingError),
    Validation(Error),
}
impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        match error {
            InputError::Binding(error) => binding_error(error),
            InputError::Validation(error) => error,
        }
    }
}

pub(crate) struct InputStage;
impl InputStage {
    pub(super) fn consume(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> Result<InputReady> {
        if binding.kar_ple_binding().is_some() {
            return Err(Error::Unsupported(Stage::Input));
        }
        Self::prepare(binding, token, pos, txn).map_err(Error::from)
    }
    /// Explicit load-mode-selected KAR input; missing cache/qualification is an error,
    /// never a request to retry the native provider.
    pub(super) fn consume_kar(
        binding: &ModelBinding,
        cache: &mut kar_cache::KarPleCache<'_>,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> Result<InputReady> {
        let kar = binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
        if !kar.matches(&binding.identity()) || !cache.context_matches(txn.cuda_context()?) {
            return Err(Error::IdentityMismatch);
        }
        validate_ids(binding.input_constants(), token, pos)?;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(token, pos)?;
        let rows = hash::rows(
            token.get(),
            txn.input_predecessors()?,
            binding.input_constants(),
        )?;
        let embedding_span = super::prefill_profile::span(super::prefill_profile::Stage::InputEmbedding, None);
        let embedding = binding.embedding_row(token.get()).map_err(binding_error)?;
        let streams = ResidualStreams::broadcast(&embedding)?;
        drop(embedding_span);
        let _ple_span = super::prefill_profile::span(super::prefill_profile::Stage::InputPle, None);
        let ple = cache.gather(kar, &rows)?;
        Ok(InputReady {
            binding: binding.identity(),
            token,
            position: pos,
            streams,
            ple,
            ple_rows: rows,
            deferred: false,
        })
    }
    /// `consume_kar` for the batched Original prompt: the same identity, token, position and predecessor checks, but
    /// neither the residual streams nor the PLE row are materialised. The token's embedding row is decoded once per
    /// chunk and kept in `staged`; the PLE rows it selects are recorded for the chunk-wide device gather.
    pub(super) fn consume_kar_deferred(
        binding: &ModelBinding,
        cache: &kar_cache::KarPleCache<'_>,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
        staged: &mut StagedInput,
    ) -> Result<InputReady> {
        let kar = binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
        if !kar.matches(&binding.identity()) || !cache.context_matches(txn.cuda_context()?) {
            return Err(Error::IdentityMismatch);
        }
        validate_ids(binding.input_constants(), token, pos)?;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(token, pos)?;
        let rows = hash::rows(
            token.get(),
            txn.input_predecessors()?,
            binding.input_constants(),
        )?;
        let unique = match staged.unique.get(&token.get()) {
            Some(&u) => u,
            None => {
                let embedding = binding.embedding_row(token.get()).map_err(binding_error)?;
                if embedding.len() != EMBEDDING_VALUES {
                    return Err(Error::InvalidDimension);
                }
                if embedding.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                let u = u32::try_from(staged.unique.len()).map_err(|_| Error::Overflow)?;
                staged
                    .embedding_bytes
                    .try_reserve(EMBEDDING_VALUES * 4)
                    .map_err(|_| Error::InputAllocation)?;
                for v in embedding.iter() {
                    staged.embedding_bytes.extend_from_slice(&v.to_le_bytes());
                }
                staged.unique.insert(token.get(), u);
                u
            }
        };
        staged.index.push(unique);
        staged.rows.push(rows);
        Ok(InputReady {
            binding: binding.identity(),
            token,
            position: pos,
            streams: ResidualStreams { values: Box::default() },
            ple: Box::default(),
            ple_rows: rows,
            deferred: true,
        })
    }
    /// The sixteen PLE rows of each of `tokens` (flattened), where `before` are the two tokens that precede the first
    /// of them (-1: none): the read-ahead of the chunk after the one being computed. Pure; the same rows
    /// `consume_kar_deferred` records when that chunk is staged.
    pub(super) fn ple_rows_ahead(binding: &ModelBinding, mut before: [i32; 2], tokens: &[TokenId]) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len() * 16).map_err(|_| Error::InputAllocation)?;
        for &token in tokens {
            let rows = hash::rows(token.get(), before, binding.input_constants())?;
            out.extend_from_slice(&rows);
            before = [before[1], token.get() as i32];
        }
        Ok(out)
    }
    /// The PLE input rows of one verifier window: for each input token, the sixteen PLE rows its
    /// two committed predecessors select (`hash::rows`) gathered from the model's own PLE provider
    /// (the KAR archive when the model is bound to one, else the native table). Row `i`'s
    /// predecessors are the last two tokens of `predecessors ++ tokens[..i]`, exactly what a
    /// per-token step would see; the result is `tokens.len() * 2560` floats, row-major.
    pub(in crate::qwen_forward) fn original_window_ple(
        binding: &ModelBinding,
        mut kar: Option<&mut kar_cache::KarPleCache<'_>>,
        context: &Context<'_>,
        predecessors: [i32; 2],
        tokens: &[i32],
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > 8 {
            return Err(Error::InvalidDimension);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len() * EMBEDDING_VALUES)
            .map_err(|_| Error::InputAllocation)?;
        let mut before = predecessors;
        for &token in tokens {
            if !(0..VOCABULARY as i32).contains(&token) {
                return Err(Error::InvalidToken);
            }
            let rows = hash::rows(token as u32, before, binding.input_constants())?;
            if trace_ple() {
                eprintln!("DBG ple token={token} before={before:?} rows={rows:?}");
            }
            let gathered = match (binding.kar_ple_binding(), kar.as_deref_mut()) {
                (Some(provider), Some(cache)) => {
                    if !provider.matches(&binding.identity()) || !cache.context_matches(context) {
                        return Err(Error::IdentityMismatch);
                    }
                    cache.gather(provider, &rows)?
                }
                (None, None) => {
                    let pending = binding.ple_issue(&rows).map_err(|e| Error::from(InputError::Binding(e)))?;
                    gather_ple(binding, &rows, pending).map_err(Error::from)?
                }
                _ => return Err(Error::IdentityMismatch),
            };
            if gathered.len() != EMBEDDING_VALUES {
                return Err(Error::InvalidDimension);
            }
            out.extend_from_slice(&gathered);
            before = [before[1], token];
        }
        Ok(out)
    }
    fn prepare(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> std::result::Result<InputReady, InputError> {
        validate_ids(binding.input_constants(), token, pos).map_err(InputError::Validation)?;
        txn.validate_binding(&binding.identity())
            .map_err(InputError::Validation)?;
        txn.validate_input(token, pos)
            .map_err(InputError::Validation)?;
        let prior = txn.input_predecessors().map_err(InputError::Validation)?;
        let rows = hash::rows(token.get(), prior, binding.input_constants())
            .map_err(InputError::Validation)?;
        // The 16 rows depend only on the token and its predecessors: start the
        // SSD reads now so they overlap the embedding read.
        let pending = binding.ple_issue(&rows).map_err(InputError::Binding)?;
        let embedding = binding
            .embedding_row(token.get())
            .map_err(InputError::Binding)?;
        let ple = gather_ple(binding, &rows, pending)?;
        let streams = ResidualStreams::broadcast(&embedding).map_err(InputError::Validation)?;
        Ok(InputReady {
            binding: binding.identity(),
            token,
            position: pos,
            streams,
            ple,
            ple_rows: rows,
            deferred: false,
        })
    }
}
/// `LELEKA_TRACE_PLE`, read once (it sat on the per-token path of every window).
fn trace_ple() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LELEKA_TRACE_PLE").is_some())
}
fn validate_ids(
    constants: &crate::model_binding::qwen4exp_input::InputConstants,
    token: TokenId,
    pos: Position,
) -> Result<()> {
    let vocabulary = Dimension::new(u64::from(VOCABULARY))?;
    let context = Dimension::new(u64::from(constants.context_length()))?;
    if token != TokenId::new(u64::from(token.get()), vocabulary)?
        || pos != Position::new(pos.get(), context)?
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn gather_ple(
    binding: &ModelBinding,
    rows: &[u64; 16],
    pending: crate::model_binding::qwen4exp_input::PlePending,
) -> std::result::Result<Box<[f32]>, InputError> {
    let decoded = binding.ple_collect(pending).map_err(InputError::Binding)?;
    let mut decoded = decoded.into_iter();
    gather_rows(rows, |_| decoded.next().ok_or(InputBindingError::Read))
}
fn gather_rows(
    rows: &[u64; 16],
    mut read: impl FnMut(u64) -> crate::model_binding::qwen4exp_input::InputResult<Box<[f32]>>,
) -> std::result::Result<Box<[f32]>, InputError> {
    if rows
        .iter()
        .any(|&row| row >= crate::model_binding::qwen4exp_input::PLE_ROWS)
    {
        return Err(InputError::Binding(InputBindingError::Range));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(EMBEDDING_VALUES)
        .map_err(|_| InputError::Binding(InputBindingError::Allocation))?;
    for &row in rows {
        let decoded = read(row).map_err(InputError::Binding)?;
        if decoded.len() != PLE_ROW_VALUES {
            return Err(InputError::Validation(Error::InvalidDimension));
        }
        if decoded.iter().any(|v| !v.is_finite()) {
            return Err(InputError::Validation(Error::NonFinite));
        }
        output.extend_from_slice(&decoded);
    }
    Ok(output.into_boxed_slice())
}
pub(super) fn binding_error(error: InputBindingError) -> Error {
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
    pub(super) fn test_fixture(
        token: TokenId,
        position: Position,
        binding: BindingIdentity,
    ) -> Self {
        Self {
            binding,
            token,
            position,
            streams: ResidualStreams {
                values: vec![0.0; 4 * EMBEDDING_VALUES].into_boxed_slice(),
            },
            ple: vec![0.0; EMBEDDING_VALUES].into_boxed_slice(),
            ple_rows: [0; 16],
            deferred: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_binding::qwen4exp_input::{InputConstants, PLE_ROWS};
    #[test]
    fn head_major_gather_keeps_all_sixteen_read_ranges_in_order() {
        let rows = std::array::from_fn(|head| 1000 + 7 * head as u64);
        let mut calls = Vec::new();
        let actual = gather_rows(&rows, |row| {
            calls.push(row);
            Ok(vec![calls.len() as f32; PLE_ROW_VALUES].into_boxed_slice())
        })
        .unwrap();
        assert_eq!(calls, rows);
        for (head, chunk) in actual.as_chunks::<PLE_ROW_VALUES>().0.iter().enumerate() {
            assert_eq!(*chunk, [head as f32 + 1.0; PLE_ROW_VALUES]);
        }
    }
    #[test]
    fn gather_refuses_bounds_before_read_and_drops_failed_partial_results() {
        let mut calls = 0;
        let mut rows = [0; 16];
        rows[15] = PLE_ROWS;
        assert_eq!(
            gather_rows(&rows, |_| {
                calls += 1;
                Ok(vec![0.0; 160].into_boxed_slice())
            }),
            Err(InputError::Binding(InputBindingError::Range))
        );
        assert_eq!(calls, 0);
        rows[15] = 0;
        assert_eq!(
            gather_rows(&rows, |_| {
                calls += 1;
                if calls == 7 {
                    Err(InputBindingError::Read)
                } else {
                    Ok(vec![0.0; 160].into_boxed_slice())
                }
            }),
            Err(InputError::Binding(InputBindingError::Read))
        );
        assert_eq!(calls, 7);
    }
    #[test]
    fn gather_refuses_bad_shape_and_nonfinite_rows_before_publication() {
        for (values, expected) in [
            (vec![0.0; 159], Error::InvalidDimension),
            (vec![f32::NAN; 160], Error::NonFinite),
        ] {
            assert_eq!(
                gather_rows(&[0; 16], |_| Ok(values.clone().into_boxed_slice())),
                Err(InputError::Validation(expected))
            );
        }
        assert_eq!(binding_error(InputBindingError::Read), Error::InputRead);
        assert_eq!(
            binding_error(InputBindingError::Allocation),
            Error::InputAllocation
        );
    }
    #[test]
    fn validated_ids_cannot_substitute_another_vocabulary_or_context() {
        let constants = InputConstants::test_fixture();
        let vocabulary = Dimension::new(248320).unwrap();
        let context = crate::qwen_forward::contract::position_dimension();
        let token = TokenId::new(0, vocabulary).unwrap();
        let pos = Position::new(0, context).unwrap();
        assert_eq!(validate_ids(&constants, token, pos), Ok(()));
        let alien_token = TokenId::new(0, Dimension::new(99).unwrap()).unwrap();
        assert_eq!(
            validate_ids(&constants, alien_token, pos),
            Err(Error::IdentityMismatch)
        );
        let alien_pos = Position::new(0, Dimension::new(99).unwrap()).unwrap();
        assert_eq!(
            validate_ids(&constants, token, alien_pos),
            Err(Error::IdentityMismatch)
        );
    }
    #[test]
    fn broadcast_is_exact_and_has_no_partial_acceptance_for_invalid_embedding() {
        let embedding: Vec<_> = (0..2560).map(|n| n as f32 * 0.25).collect();
        let streams = ResidualStreams::broadcast(&embedding).unwrap();
        for stream in streams.values().as_chunks::<2560>().0 {
            assert_eq!(stream.as_slice(), embedding);
        }
        assert!(ResidualStreams::broadcast(&[0.0; 2559]).is_err());
        assert!(ResidualStreams::broadcast(&[f32::INFINITY; 2560]).is_err());
    }
}

// Floating PLE remains separate from token/hash preparation and runs only at
// layer one, before its GR read. Session owns the eventual atomic publication.
use super::contract::{LayerId, TokenLayer};
use super::gr::InjectedResidual;
use crate::model_binding::qwen4exp_input::{GrRole, PleMatrixRole, PleWeights};
use leleka_cuda_driver::{Bf16ProjectionShape, Context, DeviceBuffer, Error as DriverError};
use std::rc::Rc;
#[path = "ple_transport.rs"]
mod ple_transport;
const PLE_HC: usize = 10240;
const PLE_HISTORY: usize = 9 * PLE_HC;
// Conservative simultaneous charge includes both histories, all disjoint
// vectors, norms, convolution, the legacy bounded matrix block and the larger
// cached Key output. Resident weights are already charged to the Context.
const PLE_DEVICE_PEAK: usize =
    2 * PLE_HISTORY * 4 + 12 * PLE_HC * 4 + 64 * 2560 * 2 + 2560 * 4 + PLE_HC * 4 + 4 * PLE_HC * 2;

#[derive(Clone)]
pub(super) struct PleOwner(Rc<()>);
impl PleOwner {
    pub(super) fn new() -> Self {
        Self(Rc::new(()))
    }
    fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}
struct PleState {
    binding: BindingIdentity,
    owner: PleOwner,
    next_position: u64,
    history: Box<[f32]>,
}
#[derive(Clone)]
pub(super) struct PlePrior(Rc<PleState>);
impl PlePrior {
    /// Host bytes of the history window (prefix-cache accounting).
    pub(in crate::qwen_forward) fn host_bytes(&self) -> usize {
        self.0.history.len() * 4
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn oracle_history(&self) -> &[f32] {
        &self.0.history
    }
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_reset_replay_numeric_eq(&self, other: &Self) -> bool {
        self.next_position() == other.next_position()
            && self.0.history.len() == other.0.history.len()
            && self
                .0
                .history
                .iter()
                .zip(other.0.history.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn test_reset_replay_payload_bytes(&self) -> Option<usize> {
        self.0.history.len().checked_mul(4)
    }

    pub(super) fn zero(binding: BindingIdentity, owner: &PleOwner) -> Result<Self> {
        Ok(Self(Rc::new(PleState {
            binding,
            owner: owner.clone(),
            next_position: 0,
            history: ple_zeros(PLE_HISTORY)?,
        })))
    }
    pub(super) fn validate(
        &self,
        binding: &BindingIdentity,
        owner: &PleOwner,
        pos: Position,
    ) -> Result<()> {
        if !self.0.binding.matches(binding)
            || !self.0.owner.matches(owner)
            || self.next_position() != pos.get()
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn same_state(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    pub(super) fn next_position(&self) -> u64 {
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
        ple_values(&history, PLE_HISTORY)?;
        Ok(Self(Rc::new(PleState {
            binding: prior.0.binding.clone(),
            owner: prior.0.owner.clone(),
            next_position: prior
                .next_position()
                .checked_add(rows as u64)
                .ok_or(Error::Overflow)?,
            history,
        })))
    }
}
pub(super) struct PlePending {
    prior: PlePrior,
    next: PlePrior,
    identity: TokenLayer,
}
impl PlePending {
    fn new(prior: &PlePrior, identity: TokenLayer, history: Box<[f32]>) -> Result<Self> {
        if identity.layer().get() != 1 || identity.position().get() != prior.next_position() {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&history, PLE_HISTORY)?;
        Ok(Self {
            prior: prior.clone(),
            identity,
            next: PlePrior(Rc::new(PleState {
                binding: prior.0.binding.clone(),
                owner: prior.0.owner.clone(),
                next_position: prior
                    .next_position()
                    .checked_add(1)
                    .ok_or(Error::Overflow)?,
                history,
            })),
        })
    }
    pub(super) fn validate(&self, prior: &PlePrior, identity: TokenLayer) -> Result<()> {
        if !self.prior.same_state(prior) || self.identity != identity {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn into_prior(self) -> PlePrior {
        self.next
    }
    #[cfg(test)]
    pub(super) fn test_next(prior: &PlePrior, identity: &TokenLayer) -> Result<Self> {
        Self::new(prior, *identity, ple_zeros(PLE_HISTORY)?)
    }
}
pub(super) struct PleReady {
    binding: BindingIdentity,
    identity: TokenLayer,
    streams: Box<[f32]>,
    pending: Option<PlePending>,
}
/// Actual immutable sources prepared from a genuine layer-one transaction.
/// Construction validates the original layer-zero residual and KAR embedding;
/// copying these bounded inputs does not grant history or completion evidence.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct PleMicroInput {
    binding: BindingIdentity,
    identity: TokenLayer,
    embedding: Box<[f32]>,
    streams: Box<[f32]>,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(super) struct PleMicroBatchReady<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    prior: PlePrior,
    sources: Vec<PleMicroInput>,
    rows: Vec<Option<leleka_cuda_driver::PleBatchRow>>,
    next: usize,
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl PleMicroBatchReady<'_> {
    pub(super) fn take_ready(
        &mut self, binding: &ModelBinding, residual: &InjectedResidual,
        prior: &PlePrior, txn: &QwenStepTxn<'_, '_>,
    ) -> Result<PleReady> {
        if !self.binding.matches(&binding.identity())
            || !self.prior.same_state(prior)
            || !std::ptr::eq(self.context, txn.cuda_context()?)
        { return Err(Error::IdentityMismatch); }
        txn.validate_binding(&self.binding)?;
        txn.validate_ple_prior(prior)?;
        residual.validate_origin(&self.binding, GrRole::Ffn(0))?;
        let layer0 = LayerId::new(0, Dimension::new(u64::from(binding.layer_count()))?)?;
        residual.identity().validate(txn.token(), txn.position(), layer0)?;
        let source = self.sources.get(self.next).ok_or(Error::IdentityMismatch)?;
        let layer1 = LayerId::new(1, Dimension::new(u64::from(binding.layer_count()))?)?;
        source.identity.validate(txn.token(), txn.position(), layer1)?;
        let input = txn.input()?;
        txn.validate_binding(input.binding_identity())?;
        txn.validate_input(input.token(), input.position())?;
        // Bind the completed product to the actual input values of this
        // current transaction, including a replay/checkpoint boundary.
        if source.embedding.as_ref() != input.ple_embedding()
            || source.streams.as_ref() != residual.streams()
            || !source.binding.matches(&self.binding)
        { return Err(Error::IdentityMismatch); }
        let row = self.rows.get_mut(self.next).and_then(Option::take)
            .ok_or(Error::IdentityMismatch)?;
        ple_values(&row.streams, PLE_HC)?;
        let pending = PlePending::new(prior, source.identity, row.history)?;
        // This is the genuine completed causal history, not a final history
        // relabelled for an earlier position. Session admits it separately.
        self.prior = pending.next.clone();
        self.next += 1;
        Ok(PleReady {
            binding: self.binding.clone(), identity: source.identity,
            streams: row.streams, pending: Some(pending),
        })
    }
    pub(super) fn is_consumed(&self) -> bool {
        self.next == self.rows.len() && self.rows.iter().all(Option::is_none)
    }
}
impl PleReady {
    pub(super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) || self.identity.layer().get() != 1 {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(super) fn take_pending(&mut self) -> Result<PlePending> {
        self.pending.take().ok_or(Error::IdentityMismatch)
    }
}
impl InputStage {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn prepare_ple_micro_input(
        binding: &ModelBinding, residual: &InjectedResidual,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<PleMicroInput> {
        txn.validate_binding(&binding.identity())?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(0))?;
        let layer0 = LayerId::new(0, Dimension::new(u64::from(binding.layer_count()))?)?;
        residual.identity().validate(txn.token(), txn.position(), layer0)?;
        let input = txn.input()?;
        txn.validate_binding(input.binding_identity())?;
        txn.validate_input(input.token(), input.position())?;
        ple_values(input.ple_embedding(), 2560)?;
        ple_values(residual.streams(), PLE_HC)?;
        let copy = |values: &[f32]| -> Result<Box<[f32]>> {
            let mut owned = Vec::new();
            owned.try_reserve_exact(values.len()).map_err(|_| Error::InputAllocation)?;
            owned.extend_from_slice(values);
            Ok(owned.into_boxed_slice())
        };
        let layer1 = LayerId::new(1, Dimension::new(u64::from(binding.layer_count()))?)?;
        Ok(PleMicroInput {
            binding: binding.identity(),
            identity: TokenLayer::new(txn.token(), txn.position(), layer1),
            embedding: copy(input.ple_embedding())?, streams: copy(residual.streams())?,
        })
    }
    /// Whole genuine micro-window, using Original BF16/GEMM PLE arithmetic.
    /// No pending session history escapes on numerical or transport refusal.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn apply_ple_micro_cached<'ctx>(
        binding: &ModelBinding, context: &Context<'_>,
        prior: PlePrior, sources: Vec<PleMicroInput>, cache: &DenseWeightCache<'ctx>,
    ) -> Result<PleMicroBatchReady<'ctx>> {
        if !(1..=64).contains(&sources.len())
            || !prior.0.binding.matches(&binding.identity())
        { return Err(Error::IdentityMismatch); }
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let entry = cache.ple(binding, context)?;
        if !entry.weights.matches(&binding.identity()) { return Err(Error::IdentityMismatch); }
        ple_values(&prior.0.history, PLE_HISTORY)?;
        let mut embedding = Vec::new();
        let mut streams = Vec::new();
        embedding.try_reserve_exact(sources.len()*2560).map_err(|_| Error::InputAllocation)?;
        streams.try_reserve_exact(sources.len()*PLE_HC).map_err(|_| Error::InputAllocation)?;
        for (row, source) in sources.iter().enumerate() {
            if !source.binding.matches(&binding.identity())
                || source.identity.layer().get() != 1
                || source.identity.position().get() != prior.next_position()
                    .checked_add(row as u64).ok_or(Error::Overflow)?
            { return Err(Error::IdentityMismatch); }
            ple_values(&source.embedding, 2560)?;
            ple_values(&source.streams, PLE_HC)?;
            embedding.extend_from_slice(&source.embedding);
            streams.extend_from_slice(&source.streams);
        }
        let result = (|| {
            let mut queue = cache.ple_batch_queue(binding, context)?
                .ok_or(Error::IdentityMismatch)?;
            let mut workspace = cache.native_batch_workspace(binding, context)?
                .ok_or(Error::IdentityMismatch)?;
            let weights = leleka_cuda_driver::PleClosedWeights {
                key: cache.ple_key(entry)?, value: cache.ple_value(entry)?,
                aux: cache.ple_aux(entry)?,
            };
            let mut completed = queue.compose(
                &mut workspace, weights, &embedding, &streams, &prior.0.history,
            ).map_err(ple_driver_error)?;
            if completed.rows() != sources.len() { return Err(Error::IdentityMismatch); }
            if completed.numerical_refusal().is_some() { return Err(Error::NonFinite); }
            let mut rows = Vec::new();
            rows.try_reserve_exact(sources.len()).map_err(|_| Error::InputAllocation)?;
            for row in 0..sources.len() {
                rows.push(Some(completed.take_row(row).map_err(ple_driver_error)?
                    .ok_or(Error::NonFinite)?));
            }
            // Completed owner and both exclusive RefMut loans end here before
            // GR borrows the same model-lifetime vendor workspace.
            Ok(rows)
        })();
        if matches!(result, Err(Error::CudaExecution)) { failed.set(true); }
        let rows = result?;
        cache.validate(binding)?;
        Ok(PleMicroBatchReady {
            context, binding: binding.identity(), prior, sources, rows, next: 0,
        })
    }
    pub(super) fn apply_ple(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        prior: &PlePrior,
        txn: &mut QwenStepTxn,
    ) -> Result<PleReady> {
        Self::apply_ple_cached(binding, residual, prior, txn, None)
    }
    pub(super) fn apply_ple_cached(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        prior: &PlePrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<PleReady> {
        txn.validate_binding(&binding.identity())?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(0))?;
        let layer0 = LayerId::new(0, Dimension::new(u64::from(binding.layer_count()))?)?;
        residual
            .identity()
            .validate(txn.token(), txn.position(), layer0)?;
        txn.validate_ple_prior(prior)?;
        let input = txn.input()?;
        txn.validate_binding(input.binding_identity())?;
        txn.validate_input(input.token(), input.position())?;
        ple_values(input.ple_embedding(), 2560)?;
        ple_values(residual.streams(), PLE_HC)?;
        ple_values(&prior.0.history, PLE_HISTORY)?;
        let context = txn.cuda_context()?;
        ple_budget(context)?;
        let resident = cache.map(|c| c.ple(binding, context)).transpose()?;
        let weights = match resident {
            Some(entry) => entry.weights.clone(),
            None => Rc::new(binding.ple_weights().map_err(binding_error)?),
        };
        if !weights.matches(&binding.identity()) {
            return Err(Error::IdentityMismatch);
        }
        let layer1 = LayerId::new(1, Dimension::new(u64::from(binding.layer_count()))?)?;
        let identity = TokenLayer::new(txn.token(), txn.position(), layer1);
        let candidate = if let Some((cache, entry)) = cache.zip(resident) {
            ple_cuda_cached(
                context,
                binding,
                &weights,
                entry,
                cache,
                input.ple_embedding(),
                residual.streams(),
                &prior.0.history,
                identity,
            )?
        } else {
            ple_cuda(
                context,
                binding,
                &weights,
                input.ple_embedding(),
                residual.streams(),
                &prior.0.history,
                None,
            )?
        };
        let pending = PlePending::new(prior, identity, candidate.history)?;
        Ok(PleReady {
            binding: binding.identity(),
            identity,
            streams: candidate.streams,
            pending: Some(pending),
        })
    }
}
struct PleCandidate {
    streams: Box<[f32]>,
    history: Box<[f32]>,
}
#[allow(clippy::too_many_arguments)]
fn ple_cuda_cached(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &Rc<PleWeights>,
    entry: &PleResident,
    cache: &DenseWeightCache<'_>,
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    identity: TokenLayer,
) -> Result<PleCandidate> {
    // Serving admits only the existing verified resident for this invocation.
    // No actual numeric owner crosses this call or enters a checkpoint.
    cache.validate(binding)?;
    let retained = cache.ple(binding, context)?;
    if !std::ptr::eq(entry, retained)
        || !Rc::ptr_eq(weights, &entry.weights)
        || !weights.matches(&binding.identity())
        || identity.layer().get() != 1
    {
        return Err(Error::IdentityMismatch);
    }
    let context = cache.retained_context(binding, context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let key = cache.ple_key(entry)?;
    let value = cache.ple_value(entry)?;
    let aux = cache.ple_aux(entry)?;
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let result = if let Some(mut queue) = cache.ple_queue(binding, context)? {
        ple_transport::compose_queued(
            &mut queue, context, key, value, aux, embedding, streams, history, failed,
        )
    } else {
        ple_transport::compose(
            context, key, value, aux, embedding, streams, history, failed,
        )
    };
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    let result = ple_transport::compose(
        context, key, value, aux, embedding, streams, history, failed,
    );
    let candidate = result?;
    cache.validate(binding)?;
    if !weights.matches(&binding.identity()) || !Rc::ptr_eq(weights, &entry.weights) {
        return Err(Error::IdentityMismatch);
    }
    Ok(candidate)
}
fn ple_cuda(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &PleWeights,
    embedding: &[f32],
    streams: &[f32],
    history: &[f32],
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<PleCandidate> {
    let emb = ple_upload_f32(context, embedding)?;
    let key_values = ple_project(
        context,
        binding,
        weights,
        PleMatrixRole::Key,
        &emb,
        resident,
    )?;
    let value_values = ple_project(
        context,
        binding,
        weights,
        PleMatrixRole::Value,
        &emb,
        resident,
    )?;
    emb.release().map_err(ple_driver_error)?;
    let raw_key = ple_upload_f32(context, &key_values)?;
    let value = ple_upload_f32(context, &value_values)?;
    let residual = ple_upload_f32(context, streams)?;
    let prior = ple_upload_f32(context, history)?;
    let aux = resident.map(|(c, r)| c.ple_aux(r)).transpose()?;
    let norm_key_owned = if aux.is_none() {
        Some(ple_upload_f32(context, weights.norm_key())?)
    } else {
        None
    };
    let norm_query_owned = if aux.is_none() {
        Some(ple_upload_f32(context, weights.norm_query())?)
    } else {
        None
    };
    let norm_conv_owned = if aux.is_none() {
        Some(ple_upload_f32(context, weights.norm_conv())?)
    } else {
        None
    };
    let conv_owned = if aux.is_none() {
        Some(ple_upload_u16(context, weights.conv())?)
    } else {
        None
    };
    let norm_key = aux
        .map(|v| v[0])
        .or(norm_key_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let norm_query = aux
        .map(|v| v[1])
        .or(norm_query_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let norm_conv = aux
        .map(|v| v[2])
        .or(norm_conv_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let conv_weights = aux
        .map(|v| v[3])
        .or(conv_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let mut key = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut query = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut gate = context.allocate(16).map_err(ple_driver_error)?;
    let mut gated = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut normalized = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut conv = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut result = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
    let mut next = context
        .allocate(PLE_HISTORY * 4)
        .map_err(ple_driver_error)?;
    context
        .ple_grouped_norm_f32(&raw_key, norm_key, &mut key)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&key, PLE_HC)?;
    context
        .ple_grouped_norm_f32(&residual, norm_query, &mut query)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&query, PLE_HC)?;
    context
        .ple_signed_gate_f32(&key, &query, &mut gate)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&gate, 4)?;
    context
        .ple_broadcast_f32(&value, &gate, &mut gated)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&gated, PLE_HC)?;
    context
        .ple_grouped_norm_f32(&gated, norm_conv, &mut normalized)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&normalized, PLE_HC)?;
    context
        .ple_conv_history_f32(&prior, &normalized, conv_weights, &mut conv, &mut next)
        .map_err(ple_driver_error)?;
    let _ = ple_download(&conv, PLE_HC)?;
    let next_values = ple_download(&next, PLE_HISTORY)?;
    context
        .ple_residual_f32(&residual, &gated, &conv, &mut result)
        .map_err(ple_driver_error)?;
    let result_values = ple_download(&result, PLE_HC)?;
    // No candidate can escape until fallible owned resource release succeeds.
    for buffer in [
        next, result, conv, normalized, gated, gate, query, key, prior, residual, value, raw_key,
    ] {
        buffer.release().map_err(ple_driver_error)?;
    }
    for buffer in [
        conv_owned,
        norm_conv_owned,
        norm_query_owned,
        norm_key_owned,
    ]
    .into_iter()
    .flatten()
    {
        buffer.release().map_err(ple_driver_error)?;
    }
    Ok(PleCandidate {
        streams: result_values,
        history: next_values,
    })
}
fn ple_project(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &PleWeights,
    role: PleMatrixRole,
    embedding: &DeviceBuffer<'_>,
    resident: Option<(&DenseWeightCache<'_>, &PleResident)>,
) -> Result<Box<[f32]>> {
    if role == PleMatrixRole::Key
        && let Some((cache, entry)) = resident
    {
        // Same fixed columns select the original per-row reduction. The full
        // readback must be finite before any downstream PLE state is built.
        let matrix = cache.ple_key(entry)?;
        let mut output = context.allocate(PLE_HC * 4).map_err(ple_driver_error)?;
        let result = (|| {
            context
                .bf16_f32(
                    matrix,
                    embedding,
                    &mut output,
                    Bf16ProjectionShape {
                        rows: PLE_HC,
                        columns: 2560,
                    },
                )
                .map_err(ple_driver_error)?;
            ple_download(&output, PLE_HC)
        })();
        // Attempt release even after projection/readback refusal, preserving
        // the primary error and withholding success if cleanup fails.
        let close = output.release().map_err(ple_driver_error);
        let values = result?;
        close?;
        return Ok(values);
    }
    let rows = if role == PleMatrixRole::Key {
        PLE_HC
    } else {
        2560
    };
    let mut values = Vec::new();
    values
        .try_reserve_exact(rows)
        .map_err(|_| Error::InputAllocation)?;
    // Every admitted tile overwrites all 64 outputs. Reuse one scratch buffer
    // per projection instead of allocating and freeing it for every tile.
    let mut output = context.allocate(64 * 4).map_err(ple_driver_error)?;
    for first in (0..rows).step_by(64) {
        let owned;
        let matrix = if let Some((cache, entry)) = resident {
            owned = None;
            cache.ple_value_tile(entry, first)?
        } else {
            let block = binding
                .ple_matrix_block(weights, role, first, 64)
                .map_err(binding_error)?;
            if block.rows() != 64 || block.bytes().len() != 64 * 2560 * 2 {
                return Err(Error::InvalidDimension);
            }
            owned = Some(ple_upload(context, block.bytes())?);
            owned.as_ref().ok_or(Error::IdentityMismatch)?
        };
        context
            .bf16_f32(
                matrix,
                embedding,
                &mut output,
                Bf16ProjectionShape {
                    rows: 64,
                    columns: 2560,
                },
            )
            .map_err(ple_driver_error)?;
        let decoded = ple_download(&output, 64)?;
        values.extend_from_slice(&decoded);
        if let Some(matrix) = owned {
            matrix.release().map_err(ple_driver_error)?;
        }
    }
    output.release().map_err(ple_driver_error)?;
    Ok(values.into_boxed_slice())
}
fn ple_budget(context: &Context<'_>) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(PLE_DEVICE_PEAK)
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn ple_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn ple_zeros(count: usize) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.resize(count, 0.0);
    Ok(values.into_boxed_slice())
}
fn ple_upload<'ctx>(context: &'ctx Context<'_>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut buffer = context.allocate(bytes.len()).map_err(ple_driver_error)?;
    buffer.copy_from(bytes).map_err(ple_driver_error)?;
    Ok(buffer)
}
fn ple_upload_f32<'ctx>(context: &'ctx Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    ple_upload(context, &bytes)
}
fn ple_upload_u16<'ctx>(context: &'ctx Context<'_>, values: &[u16]) -> Result<DeviceBuffer<'ctx>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(2).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    ple_upload(context, &bytes)
}
fn ple_download(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let size = count.checked_mul(4).ok_or(Error::Overflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| Error::InputAllocation)?;
    bytes.resize(size, 0);
    buffer.copy_to(&mut bytes).map_err(ple_driver_error)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w)),
    );
    ple_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
fn ple_driver_error(error: DriverError) -> Error {
    #[cfg(test)]
    eprintln!("PUBLIC CUDA raw adapter=input-ple error={error:?}");
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::Input),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
#[cfg(test)]
mod ple_tests {
    use super::*;
    #[test]
    fn ple_prior_rejects_alien_reset_identity_and_pending_cannot_publish_failure() {
        let binding = BindingIdentity::test_identity();
        let owner = PleOwner::new();
        let prior = PlePrior::zero(binding.clone(), &owner).unwrap();
        let position = Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap();
        assert_eq!(prior.validate(&binding, &owner, position), Ok(()));
        assert_eq!(
            prior.validate(&binding, &PleOwner::new(), position),
            Err(Error::IdentityMismatch)
        );
        let token = TokenId::new(0, Dimension::new(248320).unwrap()).unwrap();
        let layer = LayerId::new(1, Dimension::new(48).unwrap()).unwrap();
        let identity = TokenLayer::new(token, position, layer);
        let mut bad = ple_zeros(PLE_HISTORY).unwrap();
        bad[7] = f32::NAN;
        assert!(matches!(
            PlePending::new(&prior, identity, bad),
            Err(Error::NonFinite)
        ));
        assert_eq!(prior.next_position(), 0);
        assert!(prior.0.history.iter().all(|v| v.to_bits() == 0));
        let pending = PlePending::test_next(&prior, &identity).unwrap();
        assert_eq!(pending.validate(&prior, identity), Ok(()));
        let alien = PlePrior::zero(binding, &owner).unwrap();
        assert_eq!(
            pending.validate(&alien, identity),
            Err(Error::IdentityMismatch)
        );
        assert_eq!(pending.into_prior().next_position(), 1);
        assert_eq!(prior.next_position(), 0);
    }
    #[test]
    fn ple_finite_shape_preflight_rejects_before_any_candidate() {
        assert_eq!(ple_values(&[0.0; 4], 4), Ok(()));
        assert_eq!(ple_values(&[0.0; 3], 4), Err(Error::InvalidDimension));
        assert_eq!(ple_values(&[f32::INFINITY; 4], 4), Err(Error::NonFinite));
        const { assert!(PLE_DEVICE_PEAK < 2 * 1024 * 1024) };
    }
}

// Original physical prompt source adapter. No fake per-row PleReady or final
// history assigned to earlier positions; the Root chunk journal commits the
// actual completed end state separately.
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
impl InputStage {
    pub(in crate::qwen_forward) fn prepare_original_prompt_history<'ctx>(
        binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,context:&Context<'_>,
        txn:&super::session::original_prompt::OriginalPromptTxn<'_, '_>,
    )->Result<super::prompt_device_rows::PromptPleHistory<'ctx>>{
        txn.validate_phase(GrRole::Attention(1),false)?;
        let prior=txn.ple_prior()?;
        let context=cache.retained_context(binding,context)?;
        if !std::ptr::eq(context,txn.context()?){return Err(Error::IdentityMismatch)}
        ple_values(&prior.0.history,PLE_HISTORY)?;
        let device=context.original_ple_history(&prior.0.history).map_err(ple_driver_error)?;
        cache.validate(binding)?;
        Ok(super::prompt_device_rows::PromptPleHistory::from_prior(binding.identity(),prior,device))
    }
    pub(in crate::qwen_forward) fn finish_original_prompt_history(
        binding:&ModelBinding,txn:&super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        prior:&PlePrior,completed:super::prompt_device_rows::PromptPleHistory<'_>,
    )->Result<()> {
        let next=Self::finish_prompt_device_history(binding,prior,completed)?;
        txn.stage_ple(prior,next)
    }
    pub(super) fn prepare_prompt_device_source<'source,'ctx>(
        binding:&ModelBinding,context:&'ctx Context<'ctx>,input:&'source InputReady,
        txn:&QwenStepTxn<'_, '_>,
    )->Result<super::prompt_device_rows::PromptDeviceSource<'source,'ctx>>{
        super::prompt_device_rows::PromptDeviceSource::from_current(binding,context,input,txn)
    }
    pub(super) fn prepare_prompt_device_history<'ctx>(
        binding:&ModelBinding,cache:&DenseWeightCache<'ctx>,context:&Context<'_>,
        prior:&PlePrior,txn:&QwenStepTxn<'_, '_>,
    )->Result<super::prompt_device_rows::PromptPleHistory<'ctx>>{
        txn.validate_binding(&binding.identity())?;txn.validate_ple_prior(prior)?;
        let context=cache.retained_context(binding,context)?;
        if !std::ptr::eq(context,txn.cuda_context()?){return Err(Error::IdentityMismatch)}
        ple_values(&prior.0.history,PLE_HISTORY)?;
        let device=context.original_ple_history(&prior.0.history).map_err(ple_driver_error)?;
        cache.validate(binding)?;
        Ok(super::prompt_device_rows::PromptPleHistory::from_prior(binding.identity(),prior.clone(),device))
    }
    pub(super) fn finish_prompt_device_history(
        binding:&ModelBinding,prior:&PlePrior,
        completed:super::prompt_device_rows::PromptPleHistory<'_>,
    )->Result<PlePrior>{
        let (actual_prior,count,history)=completed.into_completed(binding,prior)?;
        if count==0||count>8192||!actual_prior.same_state(prior){return Err(Error::IdentityMismatch)}
        ple_values(&history,PLE_HISTORY)?;
        Ok(PlePrior(Rc::new(PleState{
            binding:prior.0.binding.clone(),owner:prior.0.owner.clone(),
            next_position:prior.next_position().checked_add(count as u64).ok_or(Error::Overflow)?,history,
        })))
    }
}
