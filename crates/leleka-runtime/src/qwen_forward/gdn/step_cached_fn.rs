//! Moved out of the parent module by STRA-338: fn step_cached, fn project_chain_input, fn preflight_budget.

#[allow(unused_imports)]
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn step_cached<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    prior: &GdnPrior,
    current_context: &Context<'_>,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
) -> Result<GdnReady> {
    use chain::Role;
    let context = cache.retained_context(binding, current_context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let resident = cache.gdn(binding, layer.get())?;
    let weights = resident.weights.clone();
    let aux = cache.gdn_aux(resident)?;
    let mut mirror = cache.gdn_mirror(binding, layer.get(), context)?;
    let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
    let mut chain = chain::Chain::new(
        context,
        binding.identity(),
        input.identity(),
        failed.clone(),
    )?;
    chain.validate(context, &binding.identity(), input.identity())?;
    if cache.has_gdn_qk_workspace() {
        chain.set_qk_workspace(cache.gdn_qk_workspace(binding, context, input.identity())?)?;
    }
    let mut mirror_next = None;
    let operation = (|| -> Result<CandidatePair> {
        let qkv = if let Some(projection) = projection {
            // Closed actual producer import; extra H2D remains explicit.
            // Raw upload still rejects every computed output role.
            chain.import_projected_qkv(projection, binding, cache, txn, layer, input)?
        } else {
            project_chain_input(
                &mut chain,
                context,
                binding,
                &weights,
                GdnMatrixRole::Qkv,
                &input_lease,
                input.mixed(),
                cache,
            )?
        };
        let history = chain.upload(Role::History, prior.history())?;
        let (next_history, h) = chain.convolve(&history, &qkv, aux[0])?;
        let qk = chain.normalize_qk(&h, weights.epsilon())?;
        let alpha = project_chain_input(
            &mut chain,
            context,
            binding,
            &weights,
            GdnMatrixRole::Alpha,
            &input_lease,
            input.mixed(),
            cache,
        )?;
        let beta_raw = project_chain_input(
            &mut chain,
            context,
            binding,
            &weights,
            GdnMatrixRole::Beta,
            &input_lease,
            input.mixed(),
            cache,
        )?;
        let (gate, beta) = chain.gates(&alpha, &beta_raw, aux[1], aux[2])?;
        let history = next_history.into_values();
        let four_borrow = cache.gdn_four_borrow(binding, context)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let four_borrow = four_borrow_gpu::policy(four_borrow)?;
        let (readout, next) = if four_borrow {
            let inputs = chain.borrow_scalar_recurrence(prior, txn, [&qk, &h, &gate, &beta])?;
            let recurrence = mirror.compute_borrowed(prior, input.identity(), txn, inputs);
            // Attempt all retained-source frees even on recurrence refusal.
            // Keep primary failure and the shared sticky cleanup fence.
            let cleanup = chain.release_chunk_sources();
            let values = recurrence?;
            cleanup?;
            values
        } else {
            let h = h.into_values();
            let qk = qk.into_values();
            let gate = gate.into_values();
            let beta = beta.into_values();
            // Recurrence's unchanged128MiB preflight sees no additional retained
            // activation allocations. Host state/history remain the canonical proof.
            chain.drain()?;
            let (readout, next) = mirror.compute_retained(
                prior,
                input.identity(),
                chain.scope_key(),
                [&qk[..2048], &qk[2048..4096], &h[4096..], &gate, &beta],
            )?;
            (readout, next)
        };
        mirror_next = Some(next);
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        four_borrow_gpu::observe_readout(readout.test_values()?)?;
        let readout = chain.import_readout(readout, prior)?;
        let z = project_chain_input(
            &mut chain,
            context,
            binding,
            &weights,
            GdnMatrixRole::Z,
            &input_lease,
            input.mixed(),
            cache,
        )?;
        let normalized = chain.out_norm(&readout, &z, aux[3], weights.epsilon())?;
        let (matrix, kind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
        let output = chain.project_out(matrix, kind, &normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok((history, output))
    })();
    if matches!(operation, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    let cleanup = chain.finish();
    drop(input_lease);
    let result = operation.and_then(|values| cleanup.map(|()| values));
    let (history, output) = match result {
        Ok(values) => values,
        Err(primary) => {
            if let Some(next) = mirror_next {
                let _ = mirror.discard(next);
            }
            return Err(primary);
        }
    };
    let pending = mirror.publish(
        mirror_next.take().ok_or(Error::IdentityMismatch)?,
        input.identity(),
        history,
    )?;
    Ok(GdnReady {
        identity: input.identity(),
        binding: binding.identity(),
        output,
        pending: Some(pending),
    })
}

#[allow(clippy::too_many_arguments)] // Explicit closed provider and current input-lease checks.
pub(super) fn project_chain_input<'ctx>(
    chain: &mut chain::Chain<'ctx>,
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &GdnWeights,
    role: GdnMatrixRole,
    source: &GdnInputLease<'_, '_, 'ctx>,
    activation: &[f32],
    cache: &DenseWeightCache<'ctx>,
) -> Result<chain::Product> {
    let output_role = match role {
        GdnMatrixRole::Qkv => chain::Role::Qkv,
        GdnMatrixRole::Alpha => chain::Role::Alpha,
        GdnMatrixRole::Beta => chain::Role::BetaRaw,
        GdnMatrixRole::Z => chain::Role::Z,
        GdnMatrixRole::Out => return Err(Error::IdentityMismatch),
    };
    let (columns, rows) = weights.shape(role);
    validate_values(activation, columns)?;
    let activation = source.buffer(
        &binding.identity(),
        context,
        weights.layer(),
        role,
        activation,
    )?;
    let resident = cache.gdn(binding, weights.layer())?;
    if !std::ptr::eq(resident.weights.as_ref(), weights) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.gdn_matrix(resident, role)?;
    let product = chain.project(matrix, kind, activation, output_role)?;
    validate_values(product.values(), rows)?;
    Ok(product)
}
pub(super) fn preflight_budget(budget: usize, allocated: usize) -> Result<()> {
    if allocated
        .checked_add(DEVICE_PEAK)
        .is_none_or(|peak| peak > budget)
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
