//! Retained, decomposed native GDN with immutable recurrent candidates.
//! Fixed CUDA slots remain unqualified until the independent interval gate.
#![allow(dead_code)]
use super::contract::{Dimension, Error, LayerId, Result, Stage, TokenLayer};
use super::dense_weight_cache::DenseWeightCache;
use super::gr::ResidualReady;
use super::session::QwenStepTxn;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, BoundLayerKind, GdnMatrixKind, GdnMatrixRole, GdnWeights, GrRole,
    InputBindingError, ModelBinding,
};
use leleka_cuda_driver::{
    Bf16ProjectionShape, Context, DenseFormat, DeviceBuffer, Error as DriverError, ProjectionKind,
    ProjectionSpec, Q5KProjectionShape, Q6KProjectionShape,
};
#[path = "gdn_state.rs"]
mod state;
use state::GdnStateKey;
pub(super) use state::{GdnOwner, GdnPending, GdnPrior};
#[path = "gdn_state_mirror.rs"]
mod mirror;
pub(super) use mirror::{ALL_MIRROR_BYTES, GdnStateMirror};
#[path = "gdn_input_scratch.rs"]
mod input_scratch;
pub(super) use input_scratch::{GdnInputLease, GdnInputScratch};
#[path = "gdn_chain.rs"]
mod chain;
pub(in crate::qwen_forward) use chain::QkScratch;
// Original default fused T1 step (STRA-169): runtime entry of the closed `GdnFusedT1` driver program.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_fused_t1_step.rs"]
mod fused_t1_step;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_chunk_fused.rs"]
mod chunk_fused;
#[path = "gdn_chunk_device.rs"]
pub(in crate::qwen_forward) mod chunk_device;
#[path = "gdn_chunk_producer.rs"]
mod chunk_producer;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_prefill_batch.rs"]
pub(in crate::qwen_forward) mod prefill_batch;
#[path = "gdn_verification.rs"]
pub(in crate::qwen_forward) mod verification;
const WIDTH: usize = 128;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 48;
const CHANNELS: usize = 10240;
const VALUES: usize = 6144;
const HISTORY_ELEMENTS: usize = CHANNELS * 3;
const STATE_ELEMENTS: usize = WIDTH * VALUE_HEADS * WIDTH;
// Recurrence: two786432 state buffers + Q/K/V/gates/output = 6357376B.
// Independent projection tile peak < 1MiB; convolution < 0.5MiB.
const DEVICE_PEAK: usize = 128 * 1024 * 1024;
type CandidatePair = (Box<[f32]>, Box<[f32]>);
pub(in crate::qwen_forward) const FOUR_BORROW_BYTES: usize = (2 * CHANNELS + 48 + 48) * 4;
pub(super) struct GdnReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
    pending: Option<GdnPending>,
}
impl GdnReady {
    pub(super) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(super) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(super) fn take_pending(&mut self) -> Result<GdnPending> {
        self.pending.take().ok_or(Error::IdentityMismatch)
    }
}
pub(crate) struct GdnStage;
impl GdnStage {
    /// Select the native program only from this model's actual eager owner.
    /// Every verification row uses the same program/generation; ordinary
    /// chunk rows retain their real state and separate candidate.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn step_chunk_selected<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: super::session::chunk::GdnChunkRow,
        projection: Option<&mut super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<chunk_producer::ChunkReady> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if cache.has_native_qsa() {
            let program = cache.native_gdn_fused(binding, txn.cuda_context()?)?;
            return Self::step_chunk_fused(binding, layer, input, txn, cache,
                owner, row, program, projection);
        }
        Self::step_chunk(binding, layer, input, txn, cache, owner, row, projection)
    }
    pub(super) fn step(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<GdnReady> {
        Self::step_impl(binding, layer, input, prior, txn, cache, None)
    }
    pub(super) fn step_projected(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        projection: &mut super::q6_attention_columns::ProjectionRow<'_, '_>,
    ) -> Result<GdnReady> {
        Self::step_impl(
            binding,
            layer,
            input,
            prior,
            txn,
            Some(cache),
            Some(projection),
        )
    }
    fn step_impl(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
        projection: Option<&mut super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<GdnReady> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(cache) = cache.filter(|cache| cache.has_native_qsa()) {
            let owner = cache.native_gdn_fused(binding, txn.cuda_context()?)?;
            let mut fused = owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            return Self::step_fused(binding, layer, input, prior, txn, cache,
                &mut fused, projection);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Gdn,
        );
        txn.validate_binding(&binding.identity())?;
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if expected != layer || input.identity().layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        let descriptor = binding
            .ordered_layers()
            .get(layer.get() as usize)
            .ok_or(Error::InvalidLayer)?;
        if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
            return Err(Error::InvalidLayer);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        txn.validate_gdn_prior(prior, layer)?;
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        if let Some(cache) = cache {
            return step_cached(
                binding, layer, input, prior, context, cache, txn, projection,
            );
        }
        if projection.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let resident = cache.map(|c| c.gdn(binding, layer.get())).transpose()?;
        let mut mirror = cache
            .map(|c| c.gdn_mirror(binding, layer.get(), context))
            .transpose()?;
        let mut mirror_next = None;
        let operation = (|| -> Result<GdnReady> {
            let input_lease = cache
                .map(|c| c.gdn_input(binding, layer.get(), context, input.mixed()))
                .transpose()?;
            let weights = if let Some(r) = resident {
                r.weights.clone()
            } else {
                std::rc::Rc::new(binding.gdn_weights(layer.get()).map_err(binding_error)?)
            };
            let aux = cache.zip(resident).map(|(c, r)| c.gdn_aux(r)).transpose()?;
            let qkv = project(
                context,
                binding,
                &weights,
                GdnMatrixRole::Qkv,
                input.mixed(),
                cache,
                input_lease.as_ref(),
            )?;
            let (history, h) = convolve(
                context,
                prior.history(),
                &qkv,
                weights.conv(),
                aux.map(|v| v[0]),
            )?;
            let qk = normalize_qk(context, &h, weights.epsilon())?;
            let alpha = project(
                context,
                binding,
                &weights,
                GdnMatrixRole::Alpha,
                input.mixed(),
                cache,
                input_lease.as_ref(),
            )?;
            let beta_raw = project(
                context,
                binding,
                &weights,
                GdnMatrixRole::Beta,
                input.mixed(),
                cache,
                input_lease.as_ref(),
            )?;
            let (gate, beta) = gates(
                context,
                &alpha,
                &beta_raw,
                weights.dt(),
                weights.a(),
                aux.map(|v| [v[1], v[2]]),
            )?;
            let (next_state, readout) = if let Some(mirror) = mirror.as_deref_mut() {
                let (readout, next) = mirror.compute(
                    prior,
                    &qk[..2048],
                    &qk[2048..4096],
                    &h[4096..],
                    &gate,
                    &beta,
                )?;
                mirror_next = Some(next);
                (None, readout)
            } else {
                let (state, readout) = recur(
                    context,
                    prior.values(),
                    &qk[..2048],
                    &qk[2048..4096],
                    &h[4096..],
                    &gate,
                    &beta,
                )?;
                (Some(state), readout)
            };
            let z = project(
                context,
                binding,
                &weights,
                GdnMatrixRole::Z,
                input.mixed(),
                cache,
                input_lease.as_ref(),
            )?;
            let normalized = out_norm(
                context,
                &readout,
                &z,
                weights.norm(),
                weights.epsilon(),
                aux.map(|v| v[3]),
            )?;
            let output = project(
                context,
                binding,
                &weights,
                GdnMatrixRole::Out,
                &normalized,
                cache,
                None,
            )?;
            validate_values(&output, 2560)?;
            // No numeric/session candidate can retain the scratch borrow.
            drop(input_lease);
            let pending = if let Some(next) = mirror_next.take() {
                mirror
                    .as_deref_mut()
                    .ok_or(Error::IdentityMismatch)?
                    .publish(next, input.identity(), history)?
            } else {
                GdnPending::new(
                    prior,
                    input.identity(),
                    next_state.ok_or(Error::IdentityMismatch)?,
                    history,
                )?
            };
            Ok(GdnReady {
                identity: input.identity(),
                binding: binding.identity(),
                output,
                pending: Some(pending),
            })
        })();
        if let Some(next) = mirror_next {
            // Downstream failures never publish a mirror key. Explicitly free
            // the completed candidate; cleanup uncertainty poisons the cache.
            let cleanup = mirror
                .as_deref_mut()
                .ok_or(Error::IdentityMismatch)?
                .discard(next);
            if operation.is_ok() {
                cleanup?;
            }
        }
        operation
    }
}
#[allow(clippy::too_many_arguments)]
fn step_cached<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    prior: &GdnPrior,
    current_context: &Context<'_>,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    projection: Option<&mut super::q6_attention_columns::ProjectionRow<'_, '_>>,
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
fn project_chain_input<'ctx>(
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
fn preflight_budget(budget: usize, allocated: usize) -> Result<()> {
    if allocated
        .checked_add(DEVICE_PEAK)
        .is_none_or(|peak| peak > budget)
    {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
fn project(
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &GdnWeights,
    role: GdnMatrixRole,
    activation: &[f32],
    cache: Option<&DenseWeightCache<'_>>,
    source: Option<&GdnInputLease<'_, '_, '_>>,
) -> Result<Box<[f32]>> {
    let (c, r) = weights.shape(role);
    validate_values(activation, c)?;
    if let Some(source) = source {
        source.buffer(
            &binding.identity(),
            context,
            weights.layer(),
            role,
            activation,
        )?;
        let cache = cache.ok_or(Error::IdentityMismatch)?;
        let entry = cache.gdn(binding, weights.layer())?;
        if !std::ptr::eq(entry.weights.as_ref(), weights) {
            return Err(Error::IdentityMismatch);
        }
        let (matrix, kind) = cache.gdn_matrix(entry, role)?;
        return project_retained(context, matrix, kind, c, r, source);
    }
    let a = upload(context, activation)?;
    let mut owned = None;
    let (matrix, kind) = if let Some(cache) = cache {
        let entry = cache.gdn(binding, weights.layer())?;
        cache.gdn_matrix(entry, role)?
    } else {
        let block = binding
            .gdn_matrix_block(weights, role, 0, r)
            .map_err(binding_error)?;
        let mut buffer = context
            .allocate(block.bytes().len())
            .map_err(driver_error)?;
        buffer.copy_from(block.bytes()).map_err(driver_error)?;
        let kind = block.kind();
        owned = Some(buffer);
        (owned.as_ref().ok_or(Error::IdentityMismatch)?, kind)
    };
    let mut output = allocate(context, r)?;
    dispatch_projection(context, matrix, &a, &mut output, kind, c, r).map_err(driver_error)?;
    let values = download(&output, r)?;
    output.release().map_err(driver_error)?;
    if let Some(buffer) = owned {
        buffer.release().map_err(driver_error)?;
    }
    a.release().map_err(driver_error)?;
    validate_values(&values, r)?;
    Ok(values)
}

fn dispatch_projection(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    a: &DeviceBuffer<'_>,
    output: &mut DeviceBuffer<'_>,
    kind: GdnMatrixKind,
    c: usize,
    r: usize,
) -> std::result::Result<(), DriverError> {
    match kind {
        GdnMatrixKind::Bf16 => context.bf16_f32(
            matrix,
            a,
            output,
            Bf16ProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        GdnMatrixKind::Q5K => context.q5_k_q8_1(
            matrix,
            a,
            output,
            Q5KProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        GdnMatrixKind::Q6K => context.q6_k_q8_1(
            matrix,
            a,
            output,
            Q6KProjectionShape {
                rows: r,
                columns: c,
            },
        ),
        kind => context.project_q8_1(
            matrix,
            a,
            output,
            ProjectionSpec {
                rows: r,
                columns: c,
                kind: ProjectionKind::Dense(match kind {
                    GdnMatrixKind::Q8_0 => DenseFormat::Q8_0,
                    GdnMatrixKind::Q4K => DenseFormat::Q4_K,
                    GdnMatrixKind::Iq4Nl => DenseFormat::IQ4_NL,
                    GdnMatrixKind::Iq4Xs => DenseFormat::IQ4_XS,
                    _ => return Err(DriverError::InvalidProjectionShape),
                }),
            },
        ),
    }
}

fn project_retained(
    context: &Context<'_>,
    matrix: &DeviceBuffer<'_>,
    kind: GdnMatrixKind,
    columns: usize,
    rows: usize,
    source: &GdnInputLease<'_, '_, '_>,
) -> Result<Box<[f32]>> {
    // The actual device input comes only from the lease, never an unrelated buffer.
    let activation = source.activation(context, columns)?;
    let mut output = match allocate(context, rows) {
        Ok(output) => output,
        Err(error) => {
            if error == Error::CudaExecution {
                source.poison();
            }
            return Err(error);
        }
    };
    let operation = (|| {
        dispatch_projection(
            context,
            matrix,
            activation,
            &mut output,
            kind,
            columns,
            rows,
        )
        .map_err(driver_error)?;
        download(&output, rows)
    })();
    let cleanup = output.release().map_err(driver_error);
    if matches!(operation, Err(Error::CudaExecution)) || cleanup.is_err() {
        source.poison();
    }
    let values = operation?;
    cleanup?;
    Ok(values)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_input_scratch_gpu.rs"]
mod input_scratch_gpu_tests;

fn convolve(
    context: &Context<'_>,
    history: &[f32],
    input: &[f32],
    weights: &[f32],
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<CandidatePair> {
    validate_values(history, HISTORY_ELEMENTS)?;
    validate_values(input, CHANNELS)?;
    validate_values(weights, 4 * CHANNELS)?;
    let hist = upload(context, history)?;
    let x = upload(context, input)?;
    let owned = if resident.is_none() {
        Some(upload(context, weights)?)
    } else {
        None
    };
    let w = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let mut next = allocate(context, HISTORY_ELEMENTS)?;
    let mut raw = allocate(context, CHANNELS)?;
    let mut h = allocate(context, CHANNELS)?;
    context
        .gdn_conv_silu_f32(&hist, &x, w, &mut next, &mut raw, &mut h)
        .map_err(driver_error)?;
    // Validate raw too: a later SiLU must never mask a failed convolution.
    let _raw = download(&raw, CHANNELS)?;
    let next_values = download(&next, HISTORY_ELEMENTS)?;
    let h_values = download(&h, CHANNELS)?;
    release([hist, x, next, raw, h])?;
    if let Some(w) = owned {
        w.release().map_err(driver_error)?;
    }
    Ok((next_values, h_values))
}
fn normalize_qk(context: &Context<'_>, h: &[f32], epsilon: f32) -> Result<Box<[f32]>> {
    let input = upload(context, h)?;
    // Fixed ABI writes only4096 of10240 words. Initialize all other words.
    let zeros = zeros(CHANNELS)?;
    let mut output = upload(context, &zeros)?;
    context
        .gdn_qk_l2_f32(&input, &mut output, epsilon)
        .map_err(driver_error)?;
    let values = download(&output, CHANNELS)?;
    release([input, output])?;
    Ok(values)
}
fn gates(
    context: &Context<'_>,
    alpha: &[f32],
    beta: &[f32],
    dt: &[f32],
    a: &[f32],
    resident: Option<[&DeviceBuffer<'_>; 2]>,
) -> Result<CandidatePair> {
    for values in [alpha, beta, dt, a] {
        validate_values(values, 48)?;
    }
    let alpha = upload(context, alpha)?;
    let beta = upload(context, beta)?;
    let dt_owned = if resident.is_none() {
        Some(upload(context, dt)?)
    } else {
        None
    };
    let a_owned = if resident.is_none() {
        Some(upload(context, a)?)
    } else {
        None
    };
    let dt = resident
        .map(|v| v[0])
        .or(dt_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let a = resident
        .map(|v| v[1])
        .or(a_owned.as_ref())
        .ok_or(Error::IdentityMismatch)?;
    let mut gate = allocate(context, 48)?;
    let mut sigmoid = allocate(context, 48)?;
    context
        .gdn_beta_sigmoid_f32(&beta, &mut sigmoid)
        .map_err(driver_error)?;
    let sigmoid_values = download(&sigmoid, 48)?;
    context
        .gdn_gate_softplus_f32(&alpha, dt, a, &mut gate)
        .map_err(driver_error)?;
    let gate_values = download(&gate, 48)?;
    release([alpha, beta, gate, sigmoid])?;
    if let Some(v) = dt_owned {
        v.release().map_err(driver_error)?;
    }
    if let Some(v) = a_owned {
        v.release().map_err(driver_error)?;
    }
    Ok((gate_values, sigmoid_values))
}
#[allow(clippy::too_many_arguments)] // Source-defined immutable state and six operands.
fn recur(
    context: &Context<'_>,
    state: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
) -> Result<CandidatePair> {
    for (values, count) in [
        (state, STATE_ELEMENTS),
        (q, 2048),
        (k, 2048),
        (v, VALUES),
        (gate, 48),
        (beta, 48),
    ] {
        validate_values(values, count)?;
    }
    let state = upload(context, state)?;
    let q = upload(context, q)?;
    let k = upload(context, k)?;
    let v = upload(context, v)?;
    let gate = upload(context, gate)?;
    let beta = upload(context, beta)?;
    let mut next = allocate(context, STATE_ELEMENTS)?;
    let mut output = allocate(context, VALUES)?;
    context
        .gdn_step_f32(&state, &q, &k, &v, &gate, &beta, &mut next, &mut output)
        .map_err(driver_error)?;
    let next_values = download(&next, STATE_ELEMENTS)?;
    let output_values = download(&output, VALUES)?;
    release([state, q, k, v, gate, beta, next, output])?;
    Ok((next_values, output_values))
}
fn out_norm(
    context: &Context<'_>,
    input: &[f32],
    z: &[f32],
    gamma: &[f32],
    epsilon: f32,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    validate_values(input, VALUES)?;
    validate_values(z, VALUES)?;
    validate_values(gamma, 128)?;
    let input = upload(context, input)?;
    let z = upload(context, z)?;
    let owned = if resident.is_none() {
        Some(upload(context, gamma)?)
    } else {
        None
    };
    let gamma = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let mut output = allocate(context, VALUES)?;
    context
        .gdn_out_norm_f32(&input, &z, gamma, &mut output, epsilon)
        .map_err(driver_error)?;
    let values = download(&output, VALUES)?;
    release([input, z, output])?;
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(values)
}
fn allocate<'a>(context: &'a Context<'_>, count: usize) -> Result<DeviceBuffer<'a>> {
    context
        .allocate(count.checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(driver_error)
}
fn upload<'a>(context: &'a Context<'_>, values: &[f32]) -> Result<DeviceBuffer<'a>> {
    validate_values(values, values.len())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    bytes.resize(values.len() * 4, 0);
    for (word, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *word = value.to_le_bytes();
    }
    let mut buffer = context.allocate(bytes.len()).map_err(driver_error)?;
    buffer.copy_from_owned(bytes).map_err(driver_error)?;
    Ok(buffer)
}
/// `LELEKA_PREFILL_GDN_POOL` (on by default, `0` restores the allocation per layer): pooled 3.1 MB state buffers across GDN layers and chunks instead of an
/// allocation and a free per layer, and one finite scan of the downloaded state instead of two. Same values, same refusals.
pub(super) fn pool_enabled() -> bool {
    match POOL_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_PREFILL_GDN_POOL").map_or(true, |v| v != "0"))
}
static POOL_OVERRIDE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);
/// Per-arm override of the pool switch for the replay harness: 1 on, 0 off, -1 follow the environment.
pub(crate) fn set_pool_override(value: i8) {
    POOL_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
fn download_unchecked(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let size = count.checked_mul(4).ok_or(Error::Overflow)?;
    let bytes = buffer.copy_to_owned(size).map_err(driver_error)?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    values.extend(bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)));
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    Ok(values.into_boxed_slice())
}
fn download(buffer: &DeviceBuffer<'_>, count: usize) -> Result<Box<[f32]>> {
    let size = count.checked_mul(4).ok_or(Error::Overflow)?;
    let bytes = buffer.copy_to_owned(size).map_err(driver_error)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word)),
    );
    validate_values(&values, count)?;
    Ok(values.into_boxed_slice())
}
fn release<const N: usize>(buffers: [DeviceBuffer<'_>; N]) -> Result<()> {
    let mut failure = None;
    for buffer in buffers {
        if let Err(error) = buffer.release() {
            failure.get_or_insert(driver_error(error));
        }
    }
    failure.map_or(Ok(()), Err)
}
fn zeros(count: usize) -> Result<Box<[f32]>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    values.resize(count, 0.0);
    Ok(values.into_boxed_slice())
}
fn validate_values(values: &[f32], count: usize) -> Result<()> {
    if values.len() != count {
        return Err(Error::InvalidDimension);
    }
    if !all_finite(values) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
/// `values.iter().all(|v| v.is_finite())`, branch-free inside a block so the loop vectorises (the short-circuiting
/// form scanned the 786,432-float recurrent state of every layer at about one float per cycle).
fn all_finite(values: &[f32]) -> bool {
    for block in values.chunks(8192) {
        let mut bad = 0u32;
        for v in block {
            bad |= u32::from((v.to_bits() & 0x7f80_0000) == 0x7f80_0000);
        }
        if bad != 0 {
            return false;
        }
    }
    true
}
fn binding_error(error: InputBindingError) -> Error {
    match error {
        InputBindingError::Allocation => Error::InputAllocation,
        InputBindingError::Read | InputBindingError::Busy => Error::InputRead,
        InputBindingError::NonFinite => Error::NonFinite,
        InputBindingError::UnsupportedKind => Error::Unsupported(Stage::Gdn),
        _ => Error::InvalidDimension,
    }
}
pub(super) fn driver_error(error: DriverError) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
    match error {
        DriverError::UnsupportedQwenOperation
        | DriverError::UnsupportedProjection
        | DriverError::Disabled
        | DriverError::UnsupportedPlatform
        | DriverError::LibraryUnavailable => Error::Unsupported(Stage::Gdn),
        DriverError::BudgetExceeded | DriverError::HostAllocation => Error::InputAllocation,
        DriverError::ContextMismatch => Error::IdentityMismatch,
        DriverError::InvalidQ8Activation => Error::NonFinite,
        DriverError::InvalidQwenShape
        | DriverError::InvalidBf16ProjectionShape
        | DriverError::InvalidQ5KProjectionShape
        | DriverError::InvalidQ6KProjectionShape
        | DriverError::InvalidProjectionShape
        | DriverError::ShapeMismatch { .. }
        | DriverError::InvalidSize => Error::InvalidDimension,
        _ => Error::CudaExecution,
    }
}
#[cfg(test)]
type CandidateFixture = (TokenLayer, Box<[f32]>, Box<[f32]>, Box<[f32]>);
#[cfg(test)]
fn validate_candidates(
    identity: TokenLayer,
    state: Box<[f32]>,
    history: Box<[f32]>,
    output: Box<[f32]>,
) -> Result<CandidateFixture> {
    validate_values(&state, STATE_ELEMENTS)?;
    validate_values(&history, HISTORY_ELEMENTS)?;
    validate_values(&output, 2560)?;
    Ok((identity, state, history, output))
}
// Exact original native state address, never a head-major reinterpretation.
fn state_index(row: usize, head: usize, column: usize) -> Result<usize> {
    if row >= WIDTH || head >= VALUE_HEADS || column >= WIDTH {
        return Err(Error::InvalidDimension);
    }
    row.checked_mul(VALUE_HEADS)
        .and_then(|v| v.checked_add(head))
        .and_then(|v| v.checked_mul(WIDTH))
        .and_then(|v| v.checked_add(column))
        .ok_or(Error::Overflow)
}
fn key_head(head: usize) -> Result<usize> {
    if head >= VALUE_HEADS {
        return Err(Error::InvalidDimension);
    }
    Ok(head % KEY_HEADS)
}

#[cfg(test)]
mod tests {
    use super::super::contract::{Position, TokenId};
    use super::*;
    fn identity() -> TokenLayer {
        TokenLayer::new(
            TokenId::new(0, Dimension::new(248_320).unwrap()).unwrap(),
            Position::new(0, crate::qwen_forward::contract::position_dimension()).unwrap(),
            LayerId::new(0, Dimension::new(48).unwrap()).unwrap(),
        )
    }
    #[test]
    fn budget_and_typed_failures_refuse_before_weights() {
        assert_eq!(preflight_budget(DEVICE_PEAK, 0), Ok(()));
        assert_eq!(
            preflight_budget(DEVICE_PEAK, 1),
            Err(Error::InputAllocation)
        );
        assert_eq!(
            preflight_budget(usize::MAX, usize::MAX),
            Err(Error::InputAllocation)
        );
        assert_eq!(binding_error(InputBindingError::Read), Error::InputRead);
        assert_eq!(
            binding_error(InputBindingError::Allocation),
            Error::InputAllocation
        );
        assert_eq!(
            driver_error(DriverError::UnsupportedQwenOperation),
            Error::Unsupported(Stage::Gdn)
        );
        assert_eq!(
            driver_error(DriverError::ContextPoisoned),
            Error::CudaExecution
        );
    }
    #[test]
    fn branch_free_finite_check_equals_is_finite() {
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            f32::MIN_POSITIVE / 2.0,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7f80_0001),
        ];
        for len in [0usize, 1, 3, 8191, 8192, 8193, 20000] {
            let clean: Vec<f32> = (0..len).map(|i| specials[i % 6]).collect();
            assert_eq!(all_finite(&clean), clean.iter().all(|v| v.is_finite()));
            assert!(all_finite(&clean));
            for (at, bad) in [(0usize, 6usize), (len / 2, 8), (len.saturating_sub(1), 10), (len / 3, 11)] {
                if len == 0 {
                    continue;
                }
                let mut values = clean.clone();
                values[at.min(len - 1)] = specials[bad];
                assert_eq!(all_finite(&values), values.iter().all(|v| v.is_finite()), "len {len} at {at}");
                assert!(!all_finite(&values));
            }
        }
        assert_eq!(validate_values(&[1.0, f32::NAN], 2), Err(Error::NonFinite));
        assert_eq!(validate_values(&[1.0], 2), Err(Error::InvalidDimension));
        assert_eq!(validate_values(&[1.0, 2.0], 2), Ok(()));
    }
    #[test]
    fn original_state_layout_and_modulo_mapping_distinguish_rivals() {
        // Literal source addresses from native_gdn.cu, independent of PTX.
        for (r, h, c, index) in [
            (0, 0, 0, 0),
            (0, 1, 0, 128),
            (1, 0, 0, 6144),
            (127, 47, 127, 786431),
        ] {
            assert_eq!(state_index(r, h, c), Ok(index));
        }
        for (h, k) in [(0, 0), (15, 15), (16, 0), (31, 15), (32, 0), (47, 15)] {
            assert_eq!(key_head(h), Ok(k));
        }
        for (r, h, c) in [(128, 0, 0), (0, 48, 0), (0, 0, 128), (usize::MAX, 0, 0)] {
            assert_eq!(state_index(r, h, c), Err(Error::InvalidDimension));
        }
        assert_eq!(key_head(48), Err(Error::InvalidDimension));
    }
    #[test]
    fn every_candidate_validates_before_ready_publication() {
        let prior = vec![-0.0_f32; STATE_ELEMENTS];
        let prior_bits: Vec<_> = prior.iter().map(|v| v.to_bits()).collect();
        for target in 0..3 {
            let mut state = vec![0.0; STATE_ELEMENTS];
            let mut history = vec![0.0; HISTORY_ELEMENTS];
            let mut output = vec![0.0; 2560];
            let values = match target {
                0 => &mut state,
                1 => &mut history,
                _ => &mut output,
            };
            *values.last_mut().unwrap() = f32::from_bits(0x7fc0_0000);
            assert!(matches!(
                validate_candidates(
                    identity(),
                    state.into_boxed_slice(),
                    history.into_boxed_slice(),
                    output.into_boxed_slice()
                ),
                Err(Error::NonFinite)
            ));
            assert_eq!(
                prior.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                prior_bits
            );
        }
        assert!(matches!(
            validate_candidates(
                identity(),
                prior.clone().into_boxed_slice(),
                vec![0.0; HISTORY_ELEMENTS - 1].into_boxed_slice(),
                vec![0.0; 2560].into_boxed_slice()
            ),
            Err(Error::InvalidDimension)
        ));
        let ready = validate_candidates(
            identity(),
            prior.into_boxed_slice(),
            vec![-0.0; HISTORY_ELEMENTS].into_boxed_slice(),
            vec![-0.0; 2560].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(ready.0, identity());
        assert!(
            ready
                .1
                .iter()
                .chain(ready.2.iter())
                .chain(ready.3.iter())
                .all(|v| v.to_bits() == 0x80000000)
        );
    }
    #[test]
    fn finite_input_overflow_must_not_hide_behind_sigmoid_zero() {
        // CPU failure-domain fact, not a CUDA or whole GDN qualification.
        let exponential = 100.0_f32.exp();
        assert!(exponential.is_infinite());
        assert_eq!(1.0 / (1.0 + exponential), 0.0);
        assert_eq!(validate_values(&[exponential], 1), Err(Error::NonFinite));
        assert_eq!(
            validate_values(&[f32::NEG_INFINITY], 1),
            Err(Error::NonFinite)
        );
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
pub(crate) use chunk_device::numeric_gpu::run_gdn_chunk_numeric;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_four_borrow_gpu.rs"]
mod four_borrow_gpu;

// Physical Original prompt output retains the same affine arena lease.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_prompt_device.rs"]
mod prompt_device;
