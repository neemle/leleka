//! Selected native fused chunk row; actual journal authority remains in
//! GdnChunkDevice/PoolRow. Original per-token fused arithmetic, not prompt B.
use super::super::session::chunk::GdnChunkRow;
use super::chain::{FusedInputs, Role};
use super::chunk_producer::ChunkReady;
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
        txn.validate_binding(&binding.identity())?;
        let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
        if expected != layer || input.identity().layer() != layer || row.identity() != input.identity() {
            return Err(Error::IdentityMismatch);
        }
        let descriptor = binding.ordered_layers().get(layer.get() as usize).ok_or(Error::InvalidLayer)?;
        if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
            return Err(Error::InvalidLayer);
        }
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        validate_values(input.mixed(), 2560)?;
        let current = txn.cuda_context()?;
        preflight_budget(current.budget_bytes(), current.allocated_bytes())?;
        let context = cache.retained_context(binding, current)?;
        owner.validate_row(&row, &binding.identity(), context)?;
        let verification = owner.is_verification();
        if verification {
            owner.bind_native_fused(&row, program.clone())?;
        }
        let failed = cache.transport_failure_flag(binding, context)?;
        let resident = cache.gdn(binding, layer.get())?;
        let weights = resident.weights.clone();
        let aux = cache.gdn_aux(resident)?;
        let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
        let mut chain = chain::Chain::new(context, binding.identity(), input.identity(), failed.clone())?;
        chain.validate(context, &binding.identity(), input.identity())?;
        if let Some(pool) = owner.verification_pool(&row)? {
            chain.set_verification_pool(pool)?;
        }
        let operation = (|| -> Result<CandidatePair> {
            let qkv = if let Some(projection) = projection {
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
            let (w_alpha, alpha_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
            if alpha_kind != GdnMatrixKind::Bf16 {
                return Err(Error::Unsupported(Stage::Gdn));
            }
            let (w_beta, beta_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Beta)?;
            if beta_kind != GdnMatrixKind::Bf16 {
                return Err(Error::Unsupported(Stage::Gdn));
            }
            let mixed =
                input_lease.buffer(&binding.identity(), context, layer.get(), GdnMatrixRole::Z, input.mixed())?;
            let (z_matrix, z_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Z)?;
            let z = chain.project_device(z_matrix, z_kind, mixed, Role::Z)?;
            let produced = {
                let (state, next) = owner.native_fused_operands(&row)?;
                let mut program = program.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
                program.validate_context(context).map_err(driver_error)?;
                let inputs = FusedInputs {
                    qkv: &qkv,
                    z: &z,
                    prior_history: owner.history()?,
                    mixed,
                    w_alpha,
                    w_beta,
                    conv_weights: aux[0],
                    dt: aux[1],
                    a: aux[2],
                    gamma: aux[3],
                    epsilon: weights.epsilon(),
                };
                if verification {
                    chain.run_fused_verification_row(&mut program, Some(state), next, inputs)?
                } else {
                    // The real ordinary chunk retains its canonical state and
                    // separate candidate. Original T1 arithmetic and complete
                    // state/history finite readbacks remain in this old producer.
                    let (produced, state_values) = chain.run_fused_row(&mut program, Some(state), next, inputs)?;
                    drop(state_values);
                    produced
                }
            };
            let (matrix, kind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
            let output = chain.project_out_device(matrix, kind, &produced.normalized)?.into_values();
            validate_values(&output, 2560)?;
            // Repeat actual row/current transaction before marking its real
            // completed candidate in-flight. No host values mint row authority.
            txn.validate_binding(&binding.identity())?;
            txn.validate_input(input.identity().token(), input.identity().position())?;
            input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
            cache.retained_context(binding, context)?;
            owner.complete_native_fused_step(&row)?;
            Ok((produced.next_history.into_values(), output))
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
        // Verification operands have returned to the actual journal pool.
        // Ordinary rows retain their real state/candidate and host history;
        // finish_row authenticates the same actual row in either case.
        let edge = owner.finish_row(row, history)?;
        Ok(ChunkReady::from_batch(input.identity(), binding.identity(), output, edge))
    }
}
