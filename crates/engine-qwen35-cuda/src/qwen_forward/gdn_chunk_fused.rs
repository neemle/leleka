//! Selected native fused chunk row; actual journal authority remains in
//! GdnChunkDevice/PoolRow. Original per-token fused arithmetic, not prompt B.
use super::super::session::chunk::GdnChunkRow;
use super::chain::FusedInputs;
use super::chunk_producer::{ChunkReady, RowEnv, check_gdn_layer, check_input_origin, settle_row};
use super::{
    CandidatePair, Context, DenseWeightCache, DeviceBuffer, DeviceChunkRow, Error, GdnLayerInput, GdnMatrixKind,
    GdnMatrixRole, GdnStage, GrRole, LayerId, ModelBinding, ProjectedQkvSource, QwenStepTxn, ResidualReady, Result,
    Stage, chain, chunk_device, driver_error, preflight_budget, validate_values,
};
use leleka_cuda_driver::GdnFusedT1;
use std::{cell::RefCell, rc::Rc};

impl GdnStage {
    pub(in crate::qwen_forward) fn step_chunk_fused<'ctx>(
        layer_input: GdnLayerInput<'_>,
        mut device_row: DeviceChunkRow<'_, 'ctx>,
        cache: &DenseWeightCache<'ctx>,
        program: Rc<RefCell<GdnFusedT1<'ctx>>>,
        source: ProjectedQkvSource<'_, '_, '_, '_>,
    ) -> Result<ChunkReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        let GdnLayerInput { binding, layer, input } = layer_input;
        check_fused_step(binding, layer, input, source.txn, &device_row.row)?;
        let current = source.txn.cuda_context()?;
        preflight_budget(current.budget_bytes(), current.allocated_bytes())?;
        let context = prepare_fused_owner(binding, cache, current, &mut device_row, &program)?;
        let env = open_fused_env(binding, layer, input, cache, context)?;
        let mut chain = env.new_chain()?;
        if let Some(pool) = device_row.owner.verification_pool(&device_row.row)? {
            chain.set_verification_pool(pool)?;
        }
        let operation = env.fused_row(&mut chain, &mut device_row, &program, source);
        let DeviceChunkRow { owner, row } = device_row;
        settle_row(env, chain, operation, owner, row)
    }
}
fn check_fused_step(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    txn: &QwenStepTxn<'_, '_>,
    row: &GdnChunkRow,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    check_gdn_layer(binding, layer, input, row.identity() != input.identity())?;
    check_input_origin(binding, layer, input, txn)?;
    validate_values(input.mixed(), 2560)
}
// The retained context, the row's validation and (on verification rows) the native fused program binding.
fn prepare_fused_owner<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    current: &Context<'_>,
    device_row: &mut DeviceChunkRow<'_, 'ctx>,
    program: &Rc<RefCell<GdnFusedT1<'ctx>>>,
) -> Result<&'ctx Context<'ctx>> {
    let context = cache.retained_context(binding, current)?;
    device_row.owner.validate_row(&device_row.row, &binding.identity(), context)?;
    if device_row.owner.is_verification() {
        device_row.owner.bind_native_fused(&device_row.row, program.clone())?;
    }
    Ok(context)
}
fn open_fused_env<'a, 'ctx>(
    binding: &'a ModelBinding,
    layer: LayerId,
    input: &'a ResidualReady,
    cache: &'a DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
) -> Result<RowEnv<'a, 'ctx>> {
    let failed = cache.transport_failure_flag(binding, context)?;
    let resident = cache.gdn(binding, layer.get())?;
    let weights = resident.weights.clone();
    let aux = cache.gdn_aux(resident)?;
    let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
    Ok(RowEnv { binding, layer, input, cache, context, resident, weights, aux, input_lease, failed })
}
// The operands the fused drain reads besides the chain's own slots.
struct FusedOperands<'a, 'ctx> {
    qkv: chain::Product,
    z: chain::DeviceOperand,
    w_alpha: &'a DeviceBuffer<'ctx>,
    w_beta: &'a DeviceBuffer<'ctx>,
    mixed: &'a DeviceBuffer<'ctx>,
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn fused_row(
        &self,
        chain: &mut chain::Chain<'ctx>,
        device_row: &mut DeviceChunkRow<'_, 'ctx>,
        program: &Rc<RefCell<GdnFusedT1<'ctx>>>,
        source: ProjectedQkvSource<'_, '_, '_, '_>,
    ) -> Result<CandidatePair> {
        let ProjectedQkvSource { txn, projection } = source;
        let operands = self.fused_operands(chain, txn, projection)?;
        let (next_history, normalized) = self.fused_drain(chain, device_row, program, &operands)?;
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out_device(matrix, kind, &normalized)?.into_values();
        validate_values(&output, 2560)?;
        // Repeat actual row/current transaction before marking its real
        // completed candidate in-flight. No host values mint row authority.
        self.recheck_fused_step(txn)?;
        device_row.owner.complete_native_fused_step(&device_row.row)?;
        Ok((next_history.into_values(), output))
    }
    fn recheck_fused_step(&self, txn: &QwenStepTxn<'_, '_>) -> Result<()> {
        txn.validate_binding(&self.binding.identity())?;
        txn.validate_input(self.input.identity().token(), self.input.identity().position())?;
        self.input.validate_origin(&self.binding.identity(), GrRole::Attention(self.layer.get()))?;
        self.cache.retained_context(self.binding, self.context)?;
        Ok(())
    }
    // A resident BF16 alpha/beta matrix; any other format is refused.
    fn bf16_matrix(&self, role: GdnMatrixRole) -> Result<&'a DeviceBuffer<'ctx>> {
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, role)?;
        if kind != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(Stage::Gdn));
        }
        Ok(matrix)
    }
    fn fused_operands(
        &self,
        chain: &mut chain::Chain<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<FusedOperands<'_, 'ctx>> {
        let qkv = if let Some(projection) = projection {
            chain.import_projected_qkv(projection, self.layer_input(), self.cache, txn)?
        } else {
            self.project(chain, GdnMatrixRole::Qkv)?
        };
        let w_alpha = self.bf16_matrix(GdnMatrixRole::Alpha)?;
        let w_beta = self.bf16_matrix(GdnMatrixRole::Beta)?;
        let mixed = self.leased_activation(GdnMatrixRole::Z)?;
        let (z_matrix, z_kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Z)?;
        let z = chain.project_device(z_matrix, z_kind, mixed, chain::Role::Z)?;
        Ok(FusedOperands { qkv, z, w_alpha, w_beta, mixed })
    }
    fn fused_drain(
        &self,
        chain: &mut chain::Chain<'ctx>,
        device_row: &DeviceChunkRow<'_, 'ctx>,
        program: &Rc<RefCell<GdnFusedT1<'ctx>>>,
        operands: &FusedOperands<'_, 'ctx>,
    ) -> Result<(chain::Product, chain::DeviceProduct)> {
        let (owner, row) = (&*device_row.owner, &device_row.row);
        let (state, next) = owner.native_fused_operands(row)?;
        let mut program = program.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
        program.validate_context(self.context).map_err(driver_error)?;
        let inputs = self.fused_inputs(owner, operands)?;
        if owner.is_verification() {
            let produced = chain.run_fused_verification_row(&mut program, Some(state), next, inputs)?;
            return Ok((produced.next_history, produced.normalized));
        }
        // The real ordinary chunk retains its canonical state and
        // separate candidate. Original T1 arithmetic and complete
        // state/history finite readbacks remain in this old producer.
        let (produced, state_values) = chain.run_fused_row(&mut program, Some(state), next, inputs)?;
        drop(state_values);
        Ok((produced.next_history, produced.normalized))
    }
    fn fused_inputs<'o>(
        &'o self,
        owner: &'o chunk_device::GdnChunkDevice<'ctx>,
        operands: &'o FusedOperands<'o, 'ctx>,
    ) -> Result<FusedInputs<'o, 'ctx>> {
        Ok(FusedInputs {
            qkv: &operands.qkv,
            z: &operands.z,
            prior_history: owner.history()?,
            mixed: operands.mixed,
            w_alpha: operands.w_alpha,
            w_beta: operands.w_beta,
            conv_weights: self.aux[0],
            dt: self.aux[1],
            a: self.aux[2],
            gamma: self.aux[3],
            epsilon: self.weights.epsilon(),
        })
    }
}
