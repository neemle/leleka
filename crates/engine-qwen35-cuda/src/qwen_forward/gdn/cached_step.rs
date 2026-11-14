//! One native GDN token step with the dense-weight cache: projections, convolution, q/k norm, gates, recurrence.
//! Runs on a step-local `Chain`, then publishes the next recurrent state through the mirror only if the whole step
//! succeeded; on failure the computed candidate is discarded and the chain is cleaned up.

#[cfg(all(test, target_arch = "x86_64"))]
use super::four_borrow_gpu;
use super::{
    CandidatePair, Context, DEVICE_PEAK, DenseWeightCache, DeviceBuffer, Error, GdnInputLease, GdnLayerInput,
    GdnMatrixKind, GdnMatrixRole, GdnPrior, GdnReady, GdnStateMirror, GdnWeights, LeaseClaim, LeasedProjection,
    MirrorStep, ModelBinding, ProjectedQkvSource, QwenStepTxn, ResidualReady, Result, chain, mirror, validate_values,
};
use crate::qwen_forward::dense_weight_cache::GdnResident;
use std::{cell::Cell, rc::Rc};

pub(super) fn step_cached<'ctx>(
    layer_input: GdnLayerInput<'_>,
    prior: &GdnPrior,
    cache: &DenseWeightCache<'ctx>,
    source: ProjectedQkvSource<'_, '_, '_, '_>,
) -> Result<GdnReady> {
    let GdnLayerInput { binding, layer, input } = layer_input;
    let ProjectedQkvSource { txn, projection } = source;
    let current_context = txn.cuda_context()?;
    let context = cache.retained_context(binding, current_context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let resident = cache.gdn(binding, layer.get())?;
    let weights = resident.weights.clone();
    let aux = cache.gdn_aux(resident)?;
    let mut mirror = cache.gdn_mirror(binding, layer.get(), context)?;
    let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
    let mut chain = open_chain(binding, input, context, cache, &failed)?;
    let step = CachedGdn { layer_input, prior, context, cache, weights: &weights, resident, aux, lease: &input_lease };
    let mut mirror_step = MirrorStep { mirror: &mut mirror, prior, candidate: None };
    let operation = step.run(&mut chain, &mut mirror_step, txn, projection);
    if matches!(operation, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    let cleanup = chain.finish();
    drop(input_lease);
    settle_cached(operation, cleanup, mirror_step, layer_input)
}

fn open_chain<'ctx>(
    binding: &ModelBinding,
    input: &ResidualReady,
    context: &'ctx Context<'ctx>,
    cache: &DenseWeightCache<'ctx>,
    failed: &Rc<Cell<bool>>,
) -> Result<chain::Chain<'ctx>> {
    let mut chain = chain::Chain::new(context, binding.identity(), input.identity(), failed.clone())?;
    chain.validate(context, &binding.identity(), input.identity())?;
    if cache.has_gdn_qk_workspace() {
        chain.set_qk_workspace(cache.gdn_qk_workspace(binding, context, input.identity())?)?;
    }
    Ok(chain)
}

/// Combines the step result with the chain cleanup, discards a computed candidate on failure and publishes on success.
fn settle_cached<'ctx>(
    operation: Result<CandidatePair>,
    cleanup: Result<()>,
    step: MirrorStep<'_, 'ctx>,
    layer_input: GdnLayerInput<'_>,
) -> Result<GdnReady> {
    let MirrorStep { mirror, candidate: mut mirror_next, .. } = step;
    let GdnLayerInput { binding, input, .. } = layer_input;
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
    let pending = mirror.publish(mirror_next.take().ok_or(Error::IdentityMismatch)?, input.identity(), history)?;
    Ok(GdnReady { identity: input.identity(), binding: binding.identity(), output, pending: Some(pending) })
}

/// The four device products the recurrence reads.
struct RecurrenceInputs {
    qk: chain::Product,
    h: chain::Product,
    gate: chain::Product,
    beta: chain::Product,
}

/// Everything one cached GDN step reads besides the chain, the mirror and the transaction.
struct CachedGdn<'a, 's, 'src, 'ctx> {
    layer_input: GdnLayerInput<'a>,
    prior: &'a GdnPrior,
    context: &'ctx Context<'ctx>,
    cache: &'a DenseWeightCache<'ctx>,
    weights: &'a GdnWeights,
    resident: &'a GdnResident,
    aux: [&'a DeviceBuffer<'ctx>; 4],
    lease: &'a GdnInputLease<'s, 'src, 'ctx>,
}

impl<'ctx> CachedGdn<'_, '_, '_, 'ctx> {
    fn project(&self, chain: &mut chain::Chain<'ctx>, role: GdnMatrixRole) -> Result<chain::Product> {
        let operands = LeasedProjection {
            binding: self.layer_input.binding,
            weights: self.weights,
            activation: self.layer_input.input.mixed(),
            lease: self.lease,
            cache: self.cache,
        };
        project_chain_input(chain, self.context, &operands, role)
    }
    fn run(
        &self,
        chain: &mut chain::Chain<'ctx>,
        step: &mut MirrorStep<'_, 'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<CandidatePair> {
        let (history, products) = self.leading_products(chain, txn, projection)?;
        let (readout, next) = self.recurrence(chain, &mut *step.mirror, txn, products)?;
        step.candidate = Some(next);
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        four_borrow_gpu::observe_readout(readout.test_values()?)?;
        let output = self.finish(chain, readout)?;
        Ok((history, output))
    }
    /// Projections, convolution, q/k normalisation and gates; returns the next history and the recurrence inputs.
    fn leading_products(
        &self,
        chain: &mut chain::Chain<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<(Box<[f32]>, RecurrenceInputs)> {
        let qkv = if let Some(projection) = projection {
            // Closed actual producer import; extra H2D remains explicit.
            // Raw upload still rejects every computed output role.
            chain.import_projected_qkv(projection, self.layer_input, self.cache, txn)?
        } else {
            self.project(chain, GdnMatrixRole::Qkv)?
        };
        let history = chain.upload(chain::Role::History, self.prior.history())?;
        let (next_history, h) = chain.convolve(&history, &qkv, self.aux[0])?;
        let qk = chain.normalize_qk(&h, self.weights.epsilon())?;
        let alpha = self.project(chain, GdnMatrixRole::Alpha)?;
        let beta_raw = self.project(chain, GdnMatrixRole::Beta)?;
        let (gate, beta) = chain.gates(&alpha, &beta_raw, self.aux[1], self.aux[2])?;
        Ok((next_history.into_values(), RecurrenceInputs { qk, h, gate, beta }))
    }
    fn recurrence(
        &self,
        chain: &mut chain::Chain<'ctx>,
        mirror: &mut GdnStateMirror<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        inputs: RecurrenceInputs,
    ) -> Result<(mirror::MirrorReadout<'ctx>, mirror::MirrorNext<'ctx>)> {
        let four_borrow = self.cache.gdn_four_borrow(self.layer_input.binding, self.context)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let four_borrow = four_borrow_gpu::policy(four_borrow)?;
        if four_borrow {
            self.borrowed_recurrence(chain, mirror, txn, &inputs)
        } else {
            self.retained_recurrence(chain, mirror, inputs)
        }
    }
    fn borrowed_recurrence(
        &self,
        chain: &mut chain::Chain<'ctx>,
        mirror: &mut GdnStateMirror<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        inputs: &RecurrenceInputs,
    ) -> Result<(mirror::MirrorReadout<'ctx>, mirror::MirrorNext<'ctx>)> {
        let products = [&inputs.qk, &inputs.h, &inputs.gate, &inputs.beta];
        let borrowed = chain.borrow_scalar_recurrence(self.prior, txn, products)?;
        let recurrence = mirror.compute_borrowed(self.prior, self.layer_input.input.identity(), txn, borrowed);
        // Attempt all retained-source frees even on recurrence refusal.
        // Keep primary failure and the shared sticky cleanup fence.
        let cleanup = chain.release_chunk_sources();
        let values = recurrence?;
        cleanup?;
        Ok(values)
    }
    fn retained_recurrence(
        &self,
        chain: &mut chain::Chain<'ctx>,
        mirror: &mut GdnStateMirror<'ctx>,
        inputs: RecurrenceInputs,
    ) -> Result<(mirror::MirrorReadout<'ctx>, mirror::MirrorNext<'ctx>)> {
        let h = inputs.h.into_values();
        let qk = inputs.qk.into_values();
        let gate = inputs.gate.into_values();
        let beta = inputs.beta.into_values();
        // Recurrence's unchanged128MiB preflight sees no additional retained
        // activation allocations. Host state/history remain the canonical proof.
        chain.drain()?;
        mirror.compute_retained(
            self.prior,
            self.layer_input.input.identity(),
            chain.scope_key(),
            [&qk[..2048], &qk[2048..4096], &h[4096..], &gate, &beta],
        )
    }
    fn finish(&self, chain: &mut chain::Chain<'ctx>, readout: mirror::MirrorReadout<'ctx>) -> Result<Box<[f32]>> {
        let readout = chain.import_readout(readout, self.prior)?;
        let z = self.project(chain, GdnMatrixRole::Z)?;
        let normalized = chain.out_norm(&readout, &z, self.aux[3], self.weights.epsilon())?;
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out(matrix, kind, &normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok(output)
    }
}

fn chain_output_role(role: GdnMatrixRole) -> Result<chain::Role> {
    Ok(match role {
        GdnMatrixRole::Qkv => chain::Role::Qkv,
        GdnMatrixRole::Alpha => chain::Role::Alpha,
        GdnMatrixRole::Beta => chain::Role::BetaRaw,
        GdnMatrixRole::Z => chain::Role::Z,
        GdnMatrixRole::Out => return Err(Error::IdentityMismatch),
    })
}
fn checked_gdn_matrix<'c, 'ctx>(
    cache: &'c DenseWeightCache<'ctx>,
    binding: &ModelBinding,
    weights: &GdnWeights,
    role: GdnMatrixRole,
) -> Result<(&'c DeviceBuffer<'ctx>, GdnMatrixKind)> {
    let resident = cache.gdn(binding, weights.layer())?;
    if !std::ptr::eq(resident.weights.as_ref(), weights) {
        return Err(Error::IdentityMismatch);
    }
    cache.gdn_matrix(resident, role)
}
pub(super) fn project_chain_input<'ctx>(
    chain: &mut chain::Chain<'ctx>,
    context: &Context<'_>,
    operands: &LeasedProjection<'_, '_, '_, 'ctx>,
    role: GdnMatrixRole,
) -> Result<chain::Product> {
    // Explicit closed provider and current input-lease checks.
    let LeasedProjection { binding, weights, activation, lease: source, cache } = *operands;
    let output_role = chain_output_role(role)?;
    let (columns, rows) = weights.shape(role);
    validate_values(activation, columns)?;
    let claim = LeaseClaim { binding: &binding.identity(), context, layer: weights.layer(), source: activation };
    let activation = source.buffer(&claim, role)?;
    let (matrix, kind) = checked_gdn_matrix(cache, binding, weights, role)?;
    let product = chain.project(matrix, kind, activation, output_role)?;
    validate_values(product.values(), rows)?;
    Ok(product)
}
pub(super) fn preflight_budget(budget: usize, allocated: usize) -> Result<()> {
    if allocated.checked_add(DEVICE_PEAK).is_none_or(|peak| peak > budget) {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
