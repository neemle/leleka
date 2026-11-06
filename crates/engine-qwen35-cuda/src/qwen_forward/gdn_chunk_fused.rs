//! Selected native fused chunk row; actual journal authority remains in
//! GdnChunkDevice/PoolRow. Original per-token fused arithmetic, not prompt B.
use super::super::session::chunk::GdnChunkRow;
use super::chain::FusedInputs;
use super::chunk_producer::{ChunkReady, RowEnv, check_gdn_layer, check_input_origin, settle_row};
use super::*;
use leleka_cuda_driver::GdnFusedT1;
use std::{cell::RefCell, rc::Rc};

impl GdnStage {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn step_chunk_fused<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'ctx>,
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: GdnChunkRow,
        program: Rc<RefCell<GdnFusedT1<'ctx>>>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<ChunkReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        check_fused_step(binding, layer, input, txn, &row)?;
        let current = txn.cuda_context()?;
        preflight_budget(current.budget_bytes(), current.allocated_bytes())?;
        let context = prepare_fused_owner(binding, cache, current, owner, &row, &program)?;
        let env = open_fused_env(binding, layer, input, cache, context)?;
        let mut chain = env.new_chain()?;
        if let Some(pool) = owner.verification_pool(&row)? {
            chain.set_verification_pool(pool)?;
        }
        let operation = env.fused_row(&mut chain, owner, &row, &program, txn, projection);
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
    owner: &mut chunk_device::GdnChunkDevice<'ctx>,
    row: &GdnChunkRow,
    program: &Rc<RefCell<GdnFusedT1<'ctx>>>,
) -> Result<&'ctx Context<'ctx>> {
    let context = cache.retained_context(binding, current)?;
    owner.validate_row(row, &binding.identity(), context)?;
    if owner.is_verification() {
        owner.bind_native_fused(row, program.clone())?;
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
        owner: &mut chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
        program: &Rc<RefCell<GdnFusedT1<'ctx>>>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<CandidatePair> {
        let operands = self.fused_operands(chain, txn, projection)?;
        let (next_history, normalized) = self.fused_drain(chain, owner, row, program, &operands)?;
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out_device(matrix, kind, &normalized)?.into_values();
        validate_values(&output, 2560)?;
        // Repeat actual row/current transaction before marking its real
        // completed candidate in-flight. No host values mint row authority.
        self.recheck_fused_step(txn)?;
        owner.complete_native_fused_step(row)?;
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
            chain.import_projected_qkv(projection, self.binding, self.cache, txn, self.layer, self.input)?
        } else {
            self.project(chain, GdnMatrixRole::Qkv)?
        };
        let w_alpha = self.bf16_matrix(GdnMatrixRole::Alpha)?;
        let w_beta = self.bf16_matrix(GdnMatrixRole::Beta)?;
        let mixed = self.input_lease.buffer(
            &self.binding.identity(),
            self.context,
            self.layer.get(),
            GdnMatrixRole::Z,
            self.input.mixed(),
        )?;
        let (z_matrix, z_kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Z)?;
        let z = chain.project_device(z_matrix, z_kind, mixed, chain::Role::Z)?;
        Ok(FusedOperands { qkv, z, w_alpha, w_beta, mixed })
    }
    fn fused_drain(
        &self,
        chain: &mut chain::Chain<'ctx>,
        owner: &chunk_device::GdnChunkDevice<'ctx>,
        row: &GdnChunkRow,
        program: &Rc<RefCell<GdnFusedT1<'ctx>>>,
        operands: &FusedOperands<'_, 'ctx>,
    ) -> Result<(chain::Product, chain::DeviceProduct)> {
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
