//! The PLE step of InputStage: validates the genuine layer-one residual and the PLE prior, composes the key, value,
//! gate and history update on the device, and returns the new streams and history as one candidate or none.
//! No session history escapes on a numerical or transport refusal; the micro-window form covers a whole window.

use super::{
    Context, DenseWeightCache, Dimension, Error, GrRole, InjectedResidual, InputReady, InputStage, LayerId,
    ModelBinding, PleCandidate, PleMicroBatchReady, PleMicroInput, PlePending, PlePrior, PleReady,
    PleResident, PleWeights, QwenStepTxn, Rc, Result, TokenLayer, binding_error, ple_budget, ple_cuda,
    ple_driver_error, ple_transport, ple_values,
};

impl InputStage {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn prepare_ple_micro_input(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<PleMicroInput> {
        check_micro_origin(binding, residual, txn)?;
        let input = check_micro_source(binding, residual, txn)?;
        let layer1 = LayerId::new(1, Dimension::new(u64::from(binding.layer_count()))?)?;
        Ok(PleMicroInput {
            binding: binding.identity(),
            identity: TokenLayer::new(txn.token(), txn.position(), layer1),
            embedding: copy_ple_values(input.ple_embedding())?,
            streams: copy_ple_values(residual.streams())?,
        })
    }
    /// Whole genuine micro-window, using Original BF16/GEMM PLE arithmetic.
    /// No pending session history escapes on numerical or transport refusal.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn apply_ple_micro_cached<'ctx>(
        binding: &ModelBinding,
        context: &Context<'_>,
        prior: PlePrior,
        sources: Vec<PleMicroInput>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<PleMicroBatchReady<'ctx>> {
        check_micro_admission(binding, &prior, sources.len())?;
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let entry = micro_entry(binding, context, cache)?;
        ple_values(&prior.0.history, binding.dims().ple_history())?;
        let (embedding, streams) = collect_micro_ple_inputs(binding, &prior, &sources)?;
        let result = compose_micro_rows(cache, (binding, context, entry), (&embedding, &streams), (&prior, &sources));
        if matches!(result, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        let rows = result?;
        cache.validate(binding)?;
        Ok(PleMicroBatchReady { context, binding: binding.identity(), prior, sources, rows, next: 0 })
    }
    pub(in super::super) fn apply_ple(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        prior: &PlePrior,
        txn: &mut QwenStepTxn,
    ) -> Result<PleReady> {
        Self::apply_ple_cached(binding, residual, prior, txn, None)
    }
    pub(in super::super) fn apply_ple_cached(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        prior: &PlePrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<PleReady> {
        check_ple_origin(binding, residual, prior, txn)?;
        let input = check_ple_input(binding, residual, prior, txn)?;
        let context = txn.cuda_context()?;
        ple_budget(context, binding.dims())?;
        let (resident, weights) = resolve_ple_weights(binding, cache, context)?;
        let layer1 = LayerId::new(1, Dimension::new(u64::from(binding.layer_count()))?)?;
        let identity = TokenLayer::new(txn.token(), txn.position(), layer1);
        let inputs = (input.ple_embedding(), residual.streams(), &prior.0.history[..]);
        let candidate = ple_candidate(context, (binding, &weights), cache.zip(resident), inputs, identity)?;
        let pending = PlePending::new(prior, identity, candidate.history)?;
        Ok(PleReady { binding: binding.identity(), identity, streams: candidate.streams, pending: Some(pending) })
    }
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
// The residual is the FFN row of layer 0 of this transaction's token.
fn check_micro_origin(binding: &ModelBinding, residual: &InjectedResidual, txn: &QwenStepTxn) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    residual.validate_origin(&binding.identity(), GrRole::Ffn(0))?;
    let layer0 = LayerId::new(0, Dimension::new(u64::from(binding.layer_count()))?)?;
    residual.identity().validate(txn.token(), txn.position(), layer0)
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
// The transaction's input is bound to its own binding and position, and its PLE values are finite.
fn check_micro_source(
    binding: &ModelBinding,
    residual: &InjectedResidual,
    txn: &QwenStepTxn,
) -> Result<Rc<InputReady>> {
    let input = txn.input()?;
    txn.validate_binding(input.binding_identity())?;
    txn.validate_input(input.token(), input.position())?;
    ple_values(input.ple_embedding(), binding.dims().n)?;
    ple_values(residual.streams(), binding.dims().hc_width())?;
    Ok(input)
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn copy_ple_values(values: &[f32]) -> Result<Box<[f32]>> {
    let mut owned = Vec::new();
    owned.try_reserve_exact(values.len()).map_err(|_| Error::InputAllocation)?;
    owned.extend_from_slice(values);
    Ok(owned.into_boxed_slice())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
// One to 64 sources, on a prior of this binding.
fn check_micro_admission(binding: &ModelBinding, prior: &PlePrior, sources: usize) -> Result<()> {
    if !(1..=64).contains(&sources) || !prior.0.binding.matches(&binding.identity()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
// The retained PLE entry of the cache, whose weights belong to the binding.
fn micro_entry<'c>(
    binding: &ModelBinding,
    context: &Context<'_>,
    cache: &'c DenseWeightCache<'_>,
) -> Result<&'c PleResident> {
    let entry = cache.ple(binding, context)?;
    if !entry.weights.matches(&binding.identity()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(entry)
}
/// The PLE weights of one binding: the weights are only valid for the binding they were read from.
#[derive(Clone, Copy)]
struct BoundPleWeights<'a> {
    binding: &'a ModelBinding,
    weights: &'a Rc<PleWeights>,
}
/// The resident PLE entry of a dense weight cache, with the cache that retains it.
#[derive(Clone, Copy)]
struct ResidentPle<'a, 'ctx> {
    cache: &'a DenseWeightCache<'ctx>,
    entry: &'a PleResident,
}
/// The host rows one PLE step consumes: the token embedding, the residual streams and the conv history.
#[derive(Clone, Copy)]
struct PleStepRows<'a> {
    embedding: &'a [f32],
    streams: &'a [f32],
    history: &'a [f32],
}
fn ple_candidate(
    context: &Context<'_>,
    (binding, weights): (&ModelBinding, &Rc<PleWeights>),
    cached: Option<(&DenseWeightCache<'_>, &PleResident)>,
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
    identity: TokenLayer,
) -> Result<PleCandidate> {
    if let Some((cache, entry)) = cached {
        let bound = BoundPleWeights { binding, weights };
        let resident = ResidentPle { cache, entry };
        ple_cuda_cached(context, bound, resident, PleStepRows { embedding, streams, history }, identity)
    } else {
        ple_cuda(context, (binding, weights), (embedding, streams, history), None)
    }
}
fn check_ple_origin(
    binding: &ModelBinding,
    residual: &InjectedResidual,
    prior: &PlePrior,
    txn: &QwenStepTxn,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    residual.validate_origin(&binding.identity(), GrRole::Ffn(0))?;
    let layer0 = LayerId::new(0, Dimension::new(u64::from(binding.layer_count()))?)?;
    residual.identity().validate(txn.token(), txn.position(), layer0)?;
    txn.validate_ple_prior(prior)
}
fn check_ple_input(
    binding: &ModelBinding,
    residual: &InjectedResidual,
    prior: &PlePrior,
    txn: &QwenStepTxn,
) -> Result<Rc<InputReady>> {
    let input = txn.input()?;
    txn.validate_binding(input.binding_identity())?;
    txn.validate_input(input.token(), input.position())?;
    let dims = binding.dims();
    ple_values(input.ple_embedding(), dims.n)?;
    ple_values(residual.streams(), dims.hc_width())?;
    ple_values(&prior.0.history, dims.ple_history())?;
    Ok(input)
}
// The resident PLE entry when there is a cache, and the weights it (or the binding) provides.
fn resolve_ple_weights<'c>(
    binding: &ModelBinding,
    cache: Option<&'c DenseWeightCache<'_>>,
    context: &Context<'_>,
) -> Result<(Option<&'c PleResident>, Rc<PleWeights>)> {
    let resident = cache.map(|c| c.ple(binding, context)).transpose()?;
    let weights = match resident {
        Some(entry) => entry.weights.clone(),
        None => Rc::new(binding.ple_weights().map_err(binding_error)?),
    };
    if !weights.matches(&binding.identity()) {
        return Err(Error::IdentityMismatch);
    }
    Ok((resident, weights))
}
pub(super) fn ple_cuda_cached(
    context: &Context<'_>,
    bound: BoundPleWeights<'_>,
    resident: ResidentPle<'_, '_>,
    rows: PleStepRows<'_>,
    identity: TokenLayer,
) -> Result<PleCandidate> {
    let BoundPleWeights { binding, weights } = bound;
    let ResidentPle { cache, entry } = resident;
    let PleStepRows { embedding, streams, history } = rows;
    check_cached_ple(cache, context, (binding, weights, entry), identity)?;
    let context = cache.retained_context(binding, context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let candidate = compose_cached_ple(cache, (binding, context, entry), (embedding, streams, history), failed)?;
    cache.validate(binding)?;
    if !weights.matches(&binding.identity()) || !Rc::ptr_eq(weights, &entry.weights) {
        return Err(Error::IdentityMismatch);
    }
    Ok(candidate)
}
// Serving admits only the existing verified resident for this invocation.
// No actual numeric owner crosses this call or enters a checkpoint.
fn check_cached_ple(
    cache: &DenseWeightCache<'_>,
    context: &Context<'_>,
    (binding, weights, entry): (&ModelBinding, &Rc<PleWeights>, &PleResident),
    identity: TokenLayer,
) -> Result<()> {
    cache.validate(binding)?;
    let retained = cache.ple(binding, context)?;
    if !std::ptr::eq(entry, retained)
        || !Rc::ptr_eq(weights, &entry.weights)
        || !weights.matches(&binding.identity())
        || identity.layer().get() != 1
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
fn compose_cached_ple(
    cache: &DenseWeightCache<'_>,
    (binding, context, entry): (&ModelBinding, &Context<'_>, &PleResident),
    (embedding, streams, history): (&[f32], &[f32], &[f32]),
    failed: Rc<std::cell::Cell<bool>>,
) -> Result<PleCandidate> {
    let key = cache.ple_key(entry)?;
    let value = cache.ple_value(entry)?;
    let aux = cache.ple_aux(entry)?;
    let weights = leleka_cuda_driver::PleClosedWeights { key, value, aux };
    let rows = ple_transport::PleRows { dims: binding.dims(), embedding, streams, history };
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let result = if let Some(mut queue) = cache.ple_queue(binding, context)? {
        ple_transport::compose_queued(&mut queue, context, weights, rows, failed)
    } else {
        ple_transport::compose(context, weights, rows, failed)
    };
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    let result = ple_transport::compose(context, weights, rows, failed);
    result
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn collect_micro_ple_inputs(
    binding: &ModelBinding,
    prior: &PlePrior,
    sources: &[PleMicroInput],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut embedding = Vec::new();
    let mut streams = Vec::new();
    embedding.try_reserve_exact(sources.len() * binding.dims().n).map_err(|_| Error::InputAllocation)?;
    streams.try_reserve_exact(sources.len() * binding.dims().hc_width()).map_err(|_| Error::InputAllocation)?;
    for (row, source) in sources.iter().enumerate() {
        if !source.binding.matches(&binding.identity())
            || source.identity.layer().get() != 1
            || source.identity.position().get()
                != prior.next_position().checked_add(row as u64).ok_or(Error::Overflow)?
        {
            return Err(Error::IdentityMismatch);
        }
        ple_values(&source.embedding, binding.dims().n)?;
        ple_values(&source.streams, binding.dims().hc_width())?;
        embedding.extend_from_slice(&source.embedding);
        streams.extend_from_slice(&source.streams);
    }
    Ok((embedding, streams))
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
fn compose_micro_rows(
    cache: &DenseWeightCache<'_>,
    (binding, context, entry): (&ModelBinding, &Context<'_>, &PleResident),
    (embedding, streams): (&[f32], &[f32]),
    (prior, sources): (&PlePrior, &[PleMicroInput]),
) -> Result<Vec<Option<leleka_cuda_driver::PleBatchRow>>> {
    let mut queue = cache.ple_batch_queue(binding, context)?.ok_or(Error::IdentityMismatch)?;
    let mut workspace = cache.native_batch_workspace(binding, context)?.ok_or(Error::IdentityMismatch)?;
    let weights = closed_ple_weights(cache, entry)?;
    let batch = leleka_cuda_driver::PleBatchSources { embedding, streams, history: &prior.0.history };
    let completed = queue.compose(&mut workspace, weights, batch).map_err(ple_driver_error)?;
    take_micro_rows(completed, sources.len())
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
// The resident key, value and auxiliary matrices of the closed PLE program.
fn closed_ple_weights<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    entry: &PleResident,
) -> Result<leleka_cuda_driver::PleClosedWeights<'a, 'ctx>> {
    Ok(leleka_cuda_driver::PleClosedWeights {
        key: cache.ple_key(entry)?,
        value: cache.ple_value(entry)?,
        aux: cache.ple_aux(entry)?,
    })
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
// Every row of the completed batch, in order; a numerical refusal withholds all of them.
fn take_micro_rows(
    mut completed: leleka_cuda_driver::PleBatchCompletion<'_, '_>,
    count: usize,
) -> Result<Vec<Option<leleka_cuda_driver::PleBatchRow>>> {
    if completed.rows() != count {
        return Err(Error::IdentityMismatch);
    }
    if completed.numerical_refusal().is_some() {
        return Err(Error::NonFinite);
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    for row in 0..count {
        rows.push(Some(completed.take_row(row).map_err(ple_driver_error)?.ok_or(Error::NonFinite)?));
    }
    // Completed owner and both exclusive RefMut loans end here before
    // GR borrows the same model-lifetime vendor workspace.
    Ok(rows)
}
