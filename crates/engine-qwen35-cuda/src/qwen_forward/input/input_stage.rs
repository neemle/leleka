//! InputStage: turns a token and position into the step's input, its embedding broadcast to the four residual streams
//! and its sixteen PLE rows, for decode (`consume`) and for KAR-backed prefill (`consume_kar`, `..._deferred`).
//! The deferred form only records rows for the chunk-wide device gather; it never materialises per-row host values.

use super::{
    Context, Dimension, Error, InputBindingError, InputError, InputReady, InputStage, ModelBinding, PleTable, Position,
    QwenStepTxn, ResidualStreams, Result, Stage, StagedInput, TokenId, VOCABULARY, binding_error, gather_rows, hash,
    kar_cache,
};

/// A prompt token with the position it occupies in the transaction.
#[derive(Clone, Copy)]
pub(in super::super) struct PositionedToken {
    pub(in super::super) token: TokenId,
    pub(in super::super) position: Position,
}

impl InputStage {
    pub(in super::super) fn consume(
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
    pub(in super::super) fn consume_kar(
        binding: &ModelBinding,
        cache: &mut kar_cache::KarPleCache<'_>,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> Result<InputReady> {
        let (kar, rows) = admit_kar_input(binding, cache, token, pos, txn)?;
        let embedding_span =
            super::super::prefill_profile::span(super::super::prefill_profile::Stage::InputEmbedding, None);
        let embedding = binding.embedding_row(token.get()).map_err(binding_error)?;
        let streams = ResidualStreams::broadcast(&embedding, binding.dims().n)?;
        drop(embedding_span);
        let _ple_span = super::super::prefill_profile::span(super::super::prefill_profile::Stage::InputPle, None);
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
    pub(in super::super) fn consume_kar_deferred(
        binding: &ModelBinding,
        cache: &kar_cache::KarPleCache<'_>,
        input: PositionedToken,
        txn: &mut QwenStepTxn,
        staged: &mut StagedInput,
    ) -> Result<InputReady> {
        let PositionedToken { token, position: pos } = input;
        let (_, rows) = admit_kar_input(binding, cache, token, pos, txn)?;
        let unique = match staged.unique.get(&token.get()) {
            Some(&u) => u,
            None => stage_new_embedding(binding, staged, token)?,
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
    pub(in super::super) fn ple_rows_ahead(
        binding: &ModelBinding,
        mut before: [i32; 2],
        tokens: &[TokenId],
    ) -> Result<Vec<u64>> {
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
        out.try_reserve_exact(tokens.len() * binding.dims().n).map_err(|_| Error::InputAllocation)?;
        let mut before = predecessors;
        for &token in tokens {
            let gathered = window_ple_row(binding, kar.as_deref_mut(), context, (token, before))?;
            out.extend_from_slice(&gathered);
            before = [before[1], token];
        }
        Ok(out)
    }
    /// `original_window_ple` for ONE window row that its window does not ask for yet: the row's sixteen PLE rows are
    /// gathered now and the KAR cache keeps the decoded values for the window's own gather of that row (same
    /// provider, same rows, so the same values).
    pub(in crate::qwen_forward) fn gather_window_row_ahead(
        binding: &ModelBinding,
        kar: &mut kar_cache::KarPleCache<'_>,
        context: &Context<'_>,
        (token, before): (i32, [i32; 2]),
    ) -> Result<()> {
        if !(0..VOCABULARY as i32).contains(&token) {
            return Err(Error::InvalidToken);
        }
        let rows = hash::rows(token as u32, before, binding.input_constants())?;
        let provider = binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
        if !provider.matches(&binding.identity()) || !kar.context_matches(context) {
            return Err(Error::IdentityMismatch);
        }
        kar.gather_ahead(provider, &rows)
    }
    pub(super) fn prepare(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        txn: &mut QwenStepTxn,
    ) -> std::result::Result<InputReady, InputError> {
        validate_ids(binding.input_constants(), token, pos).map_err(InputError::Validation)?;
        txn.validate_binding(&binding.identity()).map_err(InputError::Validation)?;
        txn.validate_input(token, pos).map_err(InputError::Validation)?;
        let prior = txn.input_predecessors().map_err(InputError::Validation)?;
        let rows = hash::rows(token.get(), prior, binding.input_constants()).map_err(InputError::Validation)?;
        // The 16 rows depend only on the token and its predecessors: start the
        // SSD reads now so they overlap the embedding read.
        let pending = binding.ple_issue(&rows).map_err(InputError::Binding)?;
        let embedding_span = super::super::prefill_profile::span(super::super::prefill_profile::Stage::InputEmbedding, None);
        let embedding = binding.embedding_row(token.get()).map_err(InputError::Binding)?;
        drop(embedding_span);
        let ple_span = super::super::prefill_profile::span(super::super::prefill_profile::Stage::InputPle, None);
        let ple = gather_ple(binding, &rows, pending)?;
        drop(ple_span);
        let streams = ResidualStreams::broadcast(&embedding, binding.dims().n).map_err(InputError::Validation)?;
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
// The KAR binding, the identity/transaction checks and the sixteen PLE rows of one input token.
fn admit_kar_input<'b>(
    binding: &'b ModelBinding,
    cache: &kar_cache::KarPleCache<'_>,
    token: TokenId,
    pos: Position,
    txn: &QwenStepTxn,
) -> Result<(&'b crate::model_binding::kar_ple_source::KarPleBinding, [u64; 16])> {
    let kar = binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
    if !kar.matches(&binding.identity()) || !cache.context_matches(txn.cuda_context()?) {
        return Err(Error::IdentityMismatch);
    }
    validate_ids(binding.input_constants(), token, pos)?;
    txn.validate_binding(&binding.identity())?;
    txn.validate_input(token, pos)?;
    let rows = hash::rows(token.get(), txn.input_predecessors()?, binding.input_constants())?;
    Ok((kar, rows))
}
// First sight of a token in this chunk: its finite embedding row joins the staged bytes.
fn stage_new_embedding(binding: &ModelBinding, staged: &mut StagedInput, token: TokenId) -> Result<u32> {
    let embedding = binding.embedding_row(token.get()).map_err(binding_error)?;
    let width = binding.dims().n;
    if embedding.len() != width {
        return Err(Error::InvalidDimension);
    }
    if embedding.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    let u = u32::try_from(staged.unique.len()).map_err(|_| Error::Overflow)?;
    staged.embedding_bytes.try_reserve(width * 4).map_err(|_| Error::InputAllocation)?;
    for v in embedding.iter() {
        staged.embedding_bytes.extend_from_slice(&v.to_le_bytes());
    }
    staged.unique.insert(token.get(), u);
    Ok(u)
}
// The PLE row of one window token from the model's own provider.
fn window_ple_row(
    binding: &ModelBinding,
    kar: Option<&mut kar_cache::KarPleCache<'_>>,
    context: &Context<'_>,
    (token, before): (i32, [i32; 2]),
) -> Result<Box<[f32]>> {
    if !(0..VOCABULARY as i32).contains(&token) {
        return Err(Error::InvalidToken);
    }
    let rows = hash::rows(token as u32, before, binding.input_constants())?;
    if binding.settings().diagnostics.trace_ple {
        eprintln!("DBG ple token={token} before={before:?} rows={rows:?}");
    }
    let gathered = gather_window_rows(binding, kar, context, &rows)?;
    if gathered.len() != binding.dims().n {
        return Err(Error::InvalidDimension);
    }
    Ok(gathered)
}
fn gather_window_rows(
    binding: &ModelBinding,
    kar: Option<&mut kar_cache::KarPleCache<'_>>,
    context: &Context<'_>,
    rows: &[u64; 16],
) -> Result<Box<[f32]>> {
    match (binding.kar_ple_binding(), kar) {
        (Some(provider), Some(cache)) => {
            if !provider.matches(&binding.identity()) || !cache.context_matches(context) {
                return Err(Error::IdentityMismatch);
            }
            cache.gather(provider, rows)
        }
        (None, None) => {
            let pending = binding.ple_issue(rows).map_err(|e| Error::from(InputError::Binding(e)))?;
            gather_ple(binding, rows, pending).map_err(Error::from)
        }
        _ => Err(Error::IdentityMismatch),
    }
}
pub(super) fn validate_ids(
    constants: &crate::model_binding::weight_binding::InputConstants,
    token: TokenId,
    pos: Position,
) -> Result<()> {
    let vocabulary = Dimension::new(u64::from(VOCABULARY))?;
    let context = Dimension::new(u64::from(constants.serving_context_cells()))?;
    if token != TokenId::new(u64::from(token.get()), vocabulary)? || pos != Position::new(pos.get(), context)? {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
pub(super) fn gather_ple(
    binding: &ModelBinding,
    rows: &[u64; 16],
    pending: crate::model_binding::weight_binding::PlePending,
) -> std::result::Result<Box<[f32]>, InputError> {
    let decoded = binding.ple_collect(pending).map_err(InputError::Binding)?;
    let mut decoded = decoded.into_iter();
    gather_rows(rows, PleTable::of(binding), |_| decoded.next().ok_or(InputBindingError::Read))
}
