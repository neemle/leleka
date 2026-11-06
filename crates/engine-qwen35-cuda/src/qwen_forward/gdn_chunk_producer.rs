//! Same original projected chain; only recurrence state stays chunk-local.
use super::super::dense_weight_cache::GdnResident;
use super::super::q6_attention_columns::RetainedRow;
use super::super::session::chunk::GdnChunkRow;
use super::*;
use leleka_cuda_driver::GdnRowQueue;
use std::{cell::Cell, rc::Rc};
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
        Self { identity, binding, output, edge }
    }
}
// The layer, binding and row identity checks every chunk row starts with. `foreign_row` is the caller's own
// verdict on the row's identity (the fused row folds it into this check; the others test it later).
pub(super) fn check_gdn_layer(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    foreign_row: bool,
) -> Result<()> {
    let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
    if expected != layer || input.identity().layer() != layer || foreign_row {
        return Err(Error::IdentityMismatch);
    }
    let descriptor = binding.ordered_layers().get(layer.get() as usize).ok_or(Error::InvalidLayer)?;
    if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
        return Err(Error::InvalidLayer);
    }
    Ok(())
}
pub(super) fn check_input_origin(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    txn: &QwenStepTxn<'_, '_>,
) -> Result<()> {
    input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    txn.validate_input(input.identity().token(), input.identity().position())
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
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        txn.validate_binding(&binding.identity())?;
        check_gdn_layer(binding, layer, input, false)?;
        check_input_origin(binding, layer, input, txn)?;
        if row.identity() != input.identity() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        // Explicit opt-in only: the closed one-drain queue never replaces the
        // scalar chain for verification rows or without the retained QK slot.
        if owner.row_queue_enabled() && cache.has_gdn_qk_workspace() {
            return step_chain_queued(binding, layer, input, owner, row, context, cache, txn, projection);
        }
        step_chain(binding, layer, input, owner, row, context, cache, txn, projection)
    }
}
// Everything one chunk row resolves from the cache before its chain runs.
pub(super) struct RowEnv<'a, 'ctx> {
    pub(super) binding: &'a ModelBinding,
    pub(super) layer: LayerId,
    pub(super) input: &'a ResidualReady,
    pub(super) cache: &'a DenseWeightCache<'ctx>,
    pub(super) context: &'ctx Context<'ctx>,
    pub(super) resident: &'a GdnResident,
    pub(super) weights: Rc<GdnWeights>,
    pub(super) aux: [&'a DeviceBuffer<'ctx>; 4],
    pub(super) input_lease: GdnInputLease<'a, 'a, 'ctx>,
    pub(super) failed: Rc<Cell<bool>>,
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn open(
        binding: &'a ModelBinding,
        layer: LayerId,
        input: &'a ResidualReady,
        cache: &'a DenseWeightCache<'ctx>,
        current_context: &Context<'_>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
    ) -> Result<Self> {
        let context = cache.retained_context(binding, current_context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let resident = cache.gdn(binding, layer.get())?;
        let weights = resident.weights.clone();
        let aux = cache.gdn_aux(resident)?;
        owner.validate_row(row, &binding.identity(), context)?;
        let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
        Ok(Self { binding, layer, input, cache, context, resident, weights, aux, input_lease, failed })
    }
    // A fresh chain bound to this row; the QK/verification slots are attached by the caller.
    pub(super) fn new_chain(&self) -> Result<chain::Chain<'ctx>> {
        let mut chain =
            chain::Chain::new(self.context, self.binding.identity(), self.input.identity(), self.failed.clone())?;
        chain.validate(self.context, &self.binding.identity(), self.input.identity())?;
        Ok(chain)
    }
    pub(super) fn project(&self, chain: &mut chain::Chain<'ctx>, role: GdnMatrixRole) -> Result<chain::Product> {
        project_chain_input(
            chain,
            self.context,
            self.binding,
            &self.weights,
            role,
            &self.input_lease,
            self.input.mixed(),
            self.cache,
        )
    }
    fn project_device(&self, chain: &mut chain::Chain<'ctx>, role: GdnMatrixRole) -> Result<chain::DeviceOperand> {
        project_device_input(
            chain,
            self.context,
            self.binding,
            &self.weights,
            role,
            &self.input_lease,
            self.input.mixed(),
            self.cache,
        )
    }
}
// The common tail of every chunk row: latch a CUDA refusal, close the chain, release the input lease, and either
// refuse the row on the owner or seal it.
pub(super) fn settle_row<'ctx>(
    env: RowEnv<'_, 'ctx>,
    chain: chain::Chain<'ctx>,
    operation: Result<CandidatePair>,
    owner: &mut chunk_device::GdnChunkDevice<'ctx>,
    row: GdnChunkRow,
) -> Result<ChunkReady> {
    if matches!(operation, Err(Error::CudaExecution)) {
        env.failed.set(true);
    }
    let cleanup = chain.finish();
    let RowEnv { binding, input, input_lease, .. } = env;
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
    Ok(ChunkReady { identity: input.identity(), binding: binding.identity(), output, edge })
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
    let env = RowEnv::open(binding, layer, input, cache, current_context, owner, &row)?;
    let mut chain = env.new_chain()?;
    if let Some(pool) = owner.verification_pool(&row)? {
        chain.set_verification_pool(pool)?;
    } else if cache.has_gdn_qk_workspace() {
        chain.set_qk_workspace(cache.gdn_qk_workspace(binding, env.context, input.identity())?)?;
    }
    let operation = env.scalar_row(&mut chain, owner, &row, txn, projection);
    settle_row(env, chain, operation, owner, row)
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn scalar_row(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<CandidatePair> {
        let (next_history, h, qk) = self.scalar_convolution(chain, owner, txn, projection)?;
        let (gate, beta) = self.scalar_gates(chain)?;
        let history = next_history.into_values();
        // Keep the genuine completed producers and every original full finite
        // host witness. This consuming borrow cannot outlive/reuse its chain,
        // row or epoch; it replaces only five redundant recurrence H2D copies.
        let readout = self.scalar_recurrence(chain, owner, row, [&qk, &h, &gate, &beta])?;
        let output = self.scalar_output(chain, &readout)?;
        Ok((history, output))
    }
    fn scalar_convolution(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<(chain::Product, chain::Product, chain::Product)> {
        let qkv = if let Some(projection) = projection {
            // Closed actual producer import; extra H2D remains explicit.
            // Raw upload still rejects every computed output role.
            chain.import_projected_qkv(projection, self.binding, self.cache, txn, self.layer, self.input)?
        } else {
            self.project(chain, GdnMatrixRole::Qkv)?
        };
        let history = chain.upload(chain::Role::History, owner.history()?)?;
        let (next_history, h) = chain.convolve(&history, &qkv, self.aux[0])?;
        let qk = chain.normalize_qk(&h, self.weights.epsilon())?;
        Ok((next_history, h, qk))
    }
    fn scalar_gates(&self, chain: &mut chain::Chain<'ctx>) -> Result<(chain::Product, chain::Product)> {
        let alpha = self.project(chain, GdnMatrixRole::Alpha)?;
        let beta_raw = self.project(chain, GdnMatrixRole::Beta)?;
        chain.gates(&alpha, &beta_raw, self.aux[1], self.aux[2])
    }
    fn scalar_recurrence(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
        products: [&chain::Product; 4],
    ) -> Result<chain::Product> {
        let inputs = chain.borrow_recurrence(row, products)?;
        let recurrence = owner.compute_borrowed(row, inputs);
        // Attempt every source cleanup even on recurrence refusal, preserving
        // its primary cause. Vacated slots are never reused in the same scope.
        let cleanup = chain.release_chunk_sources();
        let readout = recurrence?;
        cleanup?;
        chain.import_chunk_readout(readout, row)
    }
    fn scalar_output(&self, chain: &mut chain::Chain<'ctx>, readout: &chain::Product) -> Result<Box<[f32]>> {
        let z = self.project(chain, GdnMatrixRole::Z)?;
        let normalized = chain.out_norm(readout, &z, self.aux[3], self.weights.epsilon())?;
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out(matrix, kind, &normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok(output)
    }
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
    let env = RowEnv::open(binding, layer, input, cache, current_context, owner, &row)?;
    let mut chain = env.new_chain()?;
    chain.set_qk_workspace(cache.gdn_qk_workspace(binding, env.context, input.identity())?)?;
    let mut queue = owner.take_row_queue()?;
    let operation = env.queued_row(&mut chain, owner, &mut queue, &row, txn, projection);
    owner.put_row_queue(queue);
    settle_row(env, chain, operation, owner, row)
}
// Retained device rows (opt-in `project_retained`) never touch the host; host
// rows and the unprojected case keep the scalar import.
enum QueuedQkv<'ctx> {
    Host(chain::Product),
    Retained(RetainedRow<'ctx>),
}
impl<'ctx> QueuedQkv<'ctx> {
    fn as_input(&self) -> Result<chain::QkvInput<'_, 'ctx>> {
        Ok(match self {
            QueuedQkv::Host(product) => chain::QkvInput::Host(product),
            QueuedQkv::Retained(row) => {
                let (buffer, row) = row.parts()?;
                chain::QkvInput::Columns { buffer, row }
            }
        })
    }
}
// The row's operands in the order the queued drain consumes them.
struct QueuedOperands<'ctx> {
    qkv: QueuedQkv<'ctx>,
    history: chain::Product,
    alpha: chain::DeviceOperand,
    beta_raw: chain::DeviceOperand,
    z: chain::DeviceOperand,
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn queued_row(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        queue: &mut GdnRowQueue<'ctx>,
        row: &GdnChunkRow,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<CandidatePair> {
        let operands = self.queued_operands(chain, owner, txn, projection)?;
        let queued = self.queued_drain(chain, owner, queue, row, &operands)?;
        // The recurrence completed inside the clean drain; only now does the
        // row own an in-flight step that `finish_row` may seal.
        owner.complete_queued_step(row)?;
        let output = self.queued_output(chain, &queued.normalized)?;
        Ok((queued.next_history.into_values(), output))
    }
    fn queued_operands(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<QueuedOperands<'ctx>> {
        let qkv = self.queued_qkv(chain, txn, projection)?;
        let history = chain.upload(chain::Role::History, owner.history()?)?;
        let alpha = self.project_device(chain, GdnMatrixRole::Alpha)?;
        let beta_raw = self.project_device(chain, GdnMatrixRole::Beta)?;
        let z = self.project_device(chain, GdnMatrixRole::Z)?;
        Ok(QueuedOperands { qkv, history, alpha, beta_raw, z })
    }
    fn queued_qkv(
        &self,
        chain: &mut chain::Chain<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<QueuedQkv<'ctx>> {
        Ok(match projection {
            Some(projection) if projection.is_retained() => QueuedQkv::Retained(projection.take_retained(
                self.binding,
                self.cache,
                txn,
                self.layer,
                self.input,
                super::super::q6_attention_columns::Role::GdnQkv,
            )?),
            Some(projection) => QueuedQkv::Host(chain.import_projected_qkv(
                projection,
                self.binding,
                self.cache,
                txn,
                self.layer,
                self.input,
            )?),
            None => QueuedQkv::Host(self.project(chain, GdnMatrixRole::Qkv)?),
        })
    }
    fn queued_drain(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        queue: &mut GdnRowQueue<'ctx>,
        row: &GdnChunkRow,
        operands: &QueuedOperands<'ctx>,
    ) -> Result<chain::QueuedRow> {
        let (state, next_state) = owner.queue_operands(row)?;
        let qkv = operands.qkv.as_input()?;
        chain.run_row_queue(
            queue,
            chain::QueueInputs {
                history: &operands.history,
                qkv,
                alpha: &operands.alpha,
                beta_raw: &operands.beta_raw,
                z: &operands.z,
                conv_weights: self.aux[0],
                dt: self.aux[1],
                a: self.aux[2],
                gamma: self.aux[3],
                state,
                next_state,
                epsilon: self.weights.epsilon(),
            },
        )
    }
    fn queued_output(&self, chain: &mut chain::Chain<'ctx>, normalized: &chain::DeviceProduct) -> Result<Box<[f32]>> {
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out_device(matrix, kind, normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok(output)
    }
}
