//! Same original projected chain; only recurrence state stays chunk-local.
use super::super::dense_weight_cache::GdnResident;
use super::super::q6_attention_columns::RetainedRow;
use super::super::session::chunk::GdnChunkRow;
use super::{
    BindingIdentity, BoundLayerKind, CandidatePair, Context, DenseWeightCache, DeviceBuffer, DeviceChunkRow, Dimension,
    Error, GdnInputLease, GdnLayerInput, GdnMatrixRole, GdnStage, GdnWeights, GrRole, LayerId, LeaseClaim,
    LeasedProjection, ModelBinding, ProjectedQkvSource, QwenStepTxn, ResidualReady, Result, TokenLayer, chain,
    chunk_device, preflight_budget, project_chain_input, validate_values,
};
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
    pub(in crate::qwen_forward) fn step_chunk<'ctx>(
        layer_input: GdnLayerInput<'_>,
        device_row: DeviceChunkRow<'_, 'ctx>,
        cache: &DenseWeightCache<'ctx>,
        source: ProjectedQkvSource<'_, '_, '_, 'ctx>,
    ) -> Result<ChunkReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        let GdnLayerInput { binding, layer, input } = layer_input;
        let txn = source.txn;
        txn.validate_binding(&binding.identity())?;
        check_gdn_layer(binding, layer, input, false)?;
        check_input_origin(binding, layer, input, txn)?;
        if device_row.row.identity() != input.identity() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        // Explicit opt-in only: the closed one-drain queue never replaces the
        // scalar chain for verification rows or without the retained QK slot.
        if device_row.owner.row_queue_enabled() && cache.has_gdn_qk_workspace() {
            return step_chain_queued(layer_input, device_row, cache, source);
        }
        step_chain(layer_input, device_row, cache, source)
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
        layer_input: GdnLayerInput<'a>,
        cache: &'a DenseWeightCache<'ctx>,
        current_context: &Context<'_>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
    ) -> Result<Self> {
        let GdnLayerInput { binding, layer, input } = layer_input;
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
        let chain =
            chain::Chain::new(self.context, self.binding.identity(), self.input.identity(), self.failed.clone())?;
        chain.validate(self.context, &self.binding.identity(), self.input.identity())?;
        Ok(chain)
    }
    /// The layer and residual this row steps, as the group the chain importers and checks take.
    pub(super) fn layer_input(&self) -> GdnLayerInput<'a> {
        GdnLayerInput { binding: self.binding, layer: self.layer, input: self.input }
    }
    fn leased_projection(&self) -> LeasedProjection<'_, 'a, 'a, 'ctx> {
        LeasedProjection {
            binding: self.binding,
            weights: &self.weights,
            activation: self.input.mixed(),
            lease: &self.input_lease,
            cache: self.cache,
        }
    }
    /// The device copy of this row's activation held by the input lease, for the projection `role`.
    pub(super) fn leased_activation(&self, role: GdnMatrixRole) -> Result<&DeviceBuffer<'ctx>> {
        let binding = self.binding.identity();
        let claim = LeaseClaim {
            binding: &binding,
            context: self.context,
            layer: self.layer.get(),
            source: self.input.mixed(),
        };
        self.input_lease.buffer(&claim, role)
    }
    pub(super) fn project(&self, chain: &mut chain::Chain<'ctx>, role: GdnMatrixRole) -> Result<chain::Product> {
        project_chain_input(chain, self.context, &self.leased_projection(), role)
    }
    fn project_device(&self, chain: &mut chain::Chain<'ctx>, role: GdnMatrixRole) -> Result<chain::DeviceOperand> {
        project_device_input(chain, self.context, &self.leased_projection(), role)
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
fn project_device_input<'ctx>(
    chain: &mut chain::Chain<'ctx>,
    context: &Context<'_>,
    operands: &LeasedProjection<'_, '_, '_, 'ctx>,
    role: GdnMatrixRole,
) -> Result<chain::DeviceOperand> {
    // Explicit closed provider and current input-lease checks.
    let LeasedProjection { binding, weights, activation, lease: source, cache } = *operands;
    let output_role = match role {
        GdnMatrixRole::Alpha => chain::Role::Alpha,
        GdnMatrixRole::Beta => chain::Role::BetaRaw,
        GdnMatrixRole::Z => chain::Role::Z,
        GdnMatrixRole::Qkv | GdnMatrixRole::Out => return Err(Error::IdentityMismatch),
    };
    let (columns, _rows) = weights.shape(role);
    validate_values(activation, columns)?;
    let claim = LeaseClaim { binding: &binding.identity(), context, layer: weights.layer(), source: activation };
    let activation = source.buffer(&claim, role)?;
    let resident = cache.gdn(binding, weights.layer())?;
    if !std::ptr::eq(resident.weights.as_ref(), weights) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.gdn_matrix(resident, role)?;
    chain.project_device(matrix, kind, activation, output_role)
}
#[path = "gdn_chunk_producer/queued_row.rs"]
mod queued_row;
#[path = "gdn_chunk_producer/scalar_row.rs"]
mod scalar_row;
use queued_row::step_chain_queued;
use scalar_row::step_chain;
