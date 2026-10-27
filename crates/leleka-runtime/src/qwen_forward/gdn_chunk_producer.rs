//! Same original projected chain; only recurrence state stays chunk-local.
use super::super::q6_attention_columns::RetainedRow;
use super::super::session::chunk::GdnChunkRow;
use super::*;
pub(in crate::qwen_forward) struct ChunkReady {
    identity: TokenLayer,
    binding: BindingIdentity,
    output: Box<[f32]>,
    edge: chunk_device::ChunkEdge,
}
impl ChunkReady {
    pub(in crate::qwen_forward) fn identity(&self) -> TokenLayer {
        self.identity
    }
    pub(in crate::qwen_forward) fn output(&self) -> &[f32] {
        &self.output
    }
    pub(in crate::qwen_forward) fn validate_origin(&self, binding: &BindingIdentity) -> Result<()> {
        if !self.binding.matches(binding) {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn into_edge(self) -> chunk_device::ChunkEdge {
        self.edge
    }
    /// One row of a batched Strata-prefill step; minted only after the whole
    /// batch drained finite and the chunk device adopted its final state.
    pub(super) fn from_batch(
        identity: TokenLayer,
        binding: BindingIdentity,
        output: Box<[f32]>,
        edge: chunk_device::ChunkEdge,
    ) -> Self {
        Self {
            identity,
            binding,
            output,
            edge,
        }
    }
}
impl GdnStage {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn step_chunk<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: GdnChunkRow,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<ChunkReady> {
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
        if row.identity() != input.identity() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        // Explicit opt-in only: the closed one-drain queue never replaces the
        // scalar chain for verification rows or without the retained QK slot.
        if owner.row_queue_enabled() && cache.has_gdn_qk_workspace() {
            return step_chain_queued(
                binding, layer, input, owner, row, context, cache, txn, projection,
            );
        }
        step_chain(
            binding, layer, input, owner, row, context, cache, txn, projection,
        )
    }
}
// Device-only projection: the same pre-checks and library call as
// `project_chain_input`, but no host readback; the finite scan is queued.
#[allow(clippy::too_many_arguments)] // Explicit closed provider and current input-lease checks.
fn project_device_input<'ctx>(
    chain: &mut chain::Chain<'ctx>,
    context: &Context<'_>,
    binding: &ModelBinding,
    weights: &GdnWeights,
    role: GdnMatrixRole,
    source: &GdnInputLease<'_, '_, 'ctx>,
    activation: &[f32],
    cache: &DenseWeightCache<'ctx>,
) -> Result<chain::DeviceOperand> {
    let output_role = match role {
        GdnMatrixRole::Alpha => chain::Role::Alpha,
        GdnMatrixRole::Beta => chain::Role::BetaRaw,
        GdnMatrixRole::Z => chain::Role::Z,
        GdnMatrixRole::Qkv | GdnMatrixRole::Out => return Err(Error::IdentityMismatch),
    };
    let (columns, _rows) = weights.shape(role);
    validate_values(activation, columns)?;
    let activation = source.buffer(&binding.identity(), context, weights.layer(), role, activation)?;
    let resident = cache.gdn(binding, weights.layer())?;
    if !std::ptr::eq(resident.weights.as_ref(), weights) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.gdn_matrix(resident, role)?;
    chain.project_device(matrix, kind, activation, output_role)
}
#[allow(clippy::too_many_arguments)]
fn step_chain<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    owner: &mut chunk_device::GdnChunkDevice<'ctx>,
    row: super::super::session::chunk::GdnChunkRow,
    current_context: &Context<'_>,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
) -> Result<ChunkReady> {
    use chain::Role;
    let context = cache.retained_context(binding, current_context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let resident = cache.gdn(binding, layer.get())?;
    let weights = resident.weights.clone();
    let aux = cache.gdn_aux(resident)?;
    owner.validate_row(&row, &binding.identity(), context)?;
    let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
    let mut chain = chain::Chain::new(
        context,
        binding.identity(),
        input.identity(),
        failed.clone(),
    )?;
    chain.validate(context, &binding.identity(), input.identity())?;
    if let Some(pool)=owner.verification_pool(&row)? {
        chain.set_verification_pool(pool)?;
    } else if cache.has_gdn_qk_workspace() {
        chain.set_qk_workspace(cache.gdn_qk_workspace(binding, context, input.identity())?)?;
    }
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
        let history = chain.upload(Role::History, owner.history()?)?;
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
        // Keep the genuine completed producers and every original full finite
        // host witness. This consuming borrow cannot outlive/reuse its chain,
        // row or epoch; it replaces only five redundant recurrence H2D copies.
        let inputs = chain.borrow_recurrence(&row, [&qk, &h, &gate, &beta])?;
        let recurrence = owner.compute_borrowed(&row, inputs);
        // Attempt every source cleanup even on recurrence refusal, preserving
        // its primary cause. Vacated slots are never reused in the same scope.
        let cleanup = chain.release_chunk_sources();
        let readout = recurrence?;
        cleanup?;
        let readout = chain.import_chunk_readout(readout, &row)?;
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
            owner.refuse(primary);
            return Err(primary);
        }
    };
    let edge = owner.finish_row(row, history)?;
    Ok(ChunkReady {
        identity: input.identity(),
        binding: binding.identity(),
        output,
        edge,
    })
}

// Same row contract as `step_chain`; the twelve intermediate host readbacks and
// the separate launch/guard fences collapse into ONE queue drain. Alpha, raw
// beta and Z are projected first (they depend only on the current input) and
// stay on device; QKV keeps the scalar chain's import. Anything refused, at any
// point, leaves the row refused exactly as the scalar chain would.
#[allow(clippy::too_many_arguments)]
fn step_chain_queued<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    owner: &mut chunk_device::GdnChunkDevice<'ctx>,
    row: super::super::session::chunk::GdnChunkRow,
    current_context: &Context<'_>,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
) -> Result<ChunkReady> {
    use chain::Role;
    let context = cache.retained_context(binding, current_context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let resident = cache.gdn(binding, layer.get())?;
    let weights = resident.weights.clone();
    let aux = cache.gdn_aux(resident)?;
    owner.validate_row(&row, &binding.identity(), context)?;
    let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
    let mut chain = chain::Chain::new(
        context,
        binding.identity(),
        input.identity(),
        failed.clone(),
    )?;
    chain.validate(context, &binding.identity(), input.identity())?;
    chain.set_qk_workspace(cache.gdn_qk_workspace(binding, context, input.identity())?)?;
    let mut queue = owner.take_row_queue()?;
    let operation = (|| -> Result<CandidatePair> {
        // Retained device rows (opt-in `project_retained`) never touch the
        // host; host rows and the unprojected case keep the scalar import.
        enum Qkv<'ctx> {
            Host(chain::Product),
            Retained(RetainedRow<'ctx>),
        }
        let qkv = match projection {
            Some(projection) if projection.is_retained() => Qkv::Retained(projection.take_retained(
                binding,
                cache,
                txn,
                layer,
                input,
                super::super::q6_attention_columns::Role::GdnQkv,
            )?),
            Some(projection) => {
                Qkv::Host(chain.import_projected_qkv(projection, binding, cache, txn, layer, input)?)
            }
            None => Qkv::Host(project_chain_input(
                &mut chain,
                context,
                binding,
                &weights,
                GdnMatrixRole::Qkv,
                &input_lease,
                input.mixed(),
                cache,
            )?),
        };
        let history = chain.upload(Role::History, owner.history()?)?;
        let alpha = project_device_input(
            &mut chain, context, binding, &weights, GdnMatrixRole::Alpha,
            &input_lease, input.mixed(), cache,
        )?;
        let beta_raw = project_device_input(
            &mut chain, context, binding, &weights, GdnMatrixRole::Beta,
            &input_lease, input.mixed(), cache,
        )?;
        let z = project_device_input(
            &mut chain, context, binding, &weights, GdnMatrixRole::Z,
            &input_lease, input.mixed(), cache,
        )?;
        let queued = {
            let (state, next_state) = owner.queue_operands(&row)?;
            chain.run_row_queue(
                &mut queue,
                chain::QueueInputs {
                    history: &history,
                    qkv: match &qkv {
                        Qkv::Host(product) => chain::QkvInput::Host(product),
                        Qkv::Retained(row) => {
                            let (buffer, row) = row.parts()?;
                            chain::QkvInput::Columns { buffer, row }
                        }
                    },
                    alpha: &alpha,
                    beta_raw: &beta_raw,
                    z: &z,
                    conv_weights: aux[0],
                    dt: aux[1],
                    a: aux[2],
                    gamma: aux[3],
                    state,
                    next_state,
                    epsilon: weights.epsilon(),
                },
            )?
        };
        // The recurrence completed inside the clean drain; only now does the
        // row own an in-flight step that `finish_row` may seal.
        owner.complete_queued_step(&row)?;
        let (matrix, kind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
        let output = chain.project_out_device(matrix, kind, &queued.normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok((queued.next_history.into_values(), output))
    })();
    owner.put_row_queue(queue);
    if matches!(operation, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    let cleanup = chain.finish();
    drop(input_lease);
    let result = operation.and_then(|values| cleanup.map(|()| values));
    let (history, output) = match result {
        Ok(values) => values,
        Err(primary) => {
            owner.refuse(primary);
            return Err(primary);
        }
    };
    let edge = owner.finish_row(row, history)?;
    Ok(ChunkReady {
        identity: input.identity(),
        binding: binding.identity(),
        output,
        edge,
    })
}
