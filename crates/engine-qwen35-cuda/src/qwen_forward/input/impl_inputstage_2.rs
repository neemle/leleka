//! Moved out of the parent module by STRA-338: impl InputStage, fn ple_cuda_cached.

#[allow(unused_imports)]
use super::*;

impl InputStage {
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn prepare_ple_micro_input(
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
    pub(in super::super) fn apply_ple_micro_cached<'ctx>(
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
#[allow(clippy::too_many_arguments)]
pub(super) fn ple_cuda_cached(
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
