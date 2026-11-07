//! Selected T1 native GDN step on the Original default fused path (STRA-169): the runtime entry of the closed driver
//! program `GdnFusedT1`. It is the sibling of `GdnStage::step` (the retained, decomposed `native_gdn = true /
//! fused_gdn = false` chain, which stays unchanged for the decomposed path and MTP verification): same validation,
//! same projections of QKV / Z / Out, same canonical immutable host prior, same single publisher (`mirror.publish`
//! -> `GdnPending`), but conv + SiLU + L2, alpha/beta + gate, the state update and the output norm are the three
//! Original kernels in ONE drain instead of ten separately fenced launches and eleven host readbacks.
//!
//! Authority is unchanged: the immutable prior (`GdnPrior`, owner/binding/layer/position-bound), the retained cache
//! context, the current transaction and input lease, the resident mirror's key (never written; the candidate is a
//! separate buffer), and the step-local chain epoch (the pending `y` operand becomes a `DeviceProduct` only after a
//! clean complete drain). Nothing about the prompt/chunk path changes.
use super::chain::{FusedInputs, Role};
use super::chunk_producer::RowEnv;
use super::mirror::MirrorNext;
use super::*;
use leleka_cuda_driver::GdnFusedT1;

impl GdnStage {
    /// The selected T1 target step on the fused Original path. `fused` is the model-lifetime closed program owner
    /// (create and charge it with the other batched owners; `GDN_FUSED_T1_PERSISTENT_BYTES`). Requires the retained
    /// cache (the fused path has no cacheless form) and the BF16 alpha/beta matrices the Original kernel reads raw.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn step_fused<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'ctx>,
        fused: &mut GdnFusedT1<'ctx>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<GdnReady> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        Self::check_fused_layer(binding, layer, input, txn)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        txn.validate_gdn_prior(prior, layer)?;
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        step_cached_fused(binding, layer, input, prior, context, cache, txn, projection, fused)
    }

    // The transaction is bound to the model, and the layer is the input's own GDN layer of that binding.
    fn check_fused_layer(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        txn: &QwenStepTxn,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
        if expected != layer || input.identity().layer() != layer {
            return Err(Error::IdentityMismatch);
        }
        let descriptor = binding.ordered_layers().get(layer.get() as usize).ok_or(Error::InvalidLayer)?;
        if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
            return Err(Error::InvalidLayer);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn step_cached_fused<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    input: &ResidualReady,
    prior: &GdnPrior,
    current_context: &Context<'_>,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    fused: &mut GdnFusedT1<'ctx>,
) -> Result<GdnReady> {
    let context = cache.retained_context(binding, current_context)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    let resident = cache.gdn(binding, layer.get())?;
    let weights = resident.weights.clone();
    let aux = cache.gdn_aux(resident)?;
    let mut mirror = cache.gdn_mirror(binding, layer.get(), context)?;
    let input_lease = cache.gdn_input(binding, layer.get(), context, input.mixed())?;
    let env = RowEnv { binding, layer, input, cache, context, resident, weights, aux, input_lease, failed };
    let mut chain = env.new_chain()?;
    let mut mirror_next = None;
    let operation = env.cached_fused_row(&mut chain, &mut mirror, prior, (txn, projection), (fused, &mut mirror_next));
    settle_cached_fused(env, chain, &mut mirror, mirror_next, operation)
}

// The common tail: latch a CUDA refusal, close the chain, release the input lease, then publish the candidate or
// discard it.
fn settle_cached_fused<'ctx>(
    env: RowEnv<'_, 'ctx>,
    chain: chain::Chain<'ctx>,
    mirror: &mut GdnStateMirror<'ctx>,
    mut mirror_next: Option<MirrorNext<'ctx>>,
    operation: Result<(Box<[f32]>, Box<[f32]>)>,
) -> Result<GdnReady> {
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
            if let Some(next) = mirror_next {
                let _ = mirror.discard(next);
            }
            return Err(primary);
        }
    };
    let pending = mirror.publish(mirror_next.take().ok_or(Error::IdentityMismatch)?, input.identity(), history)?;
    Ok(GdnReady { identity: input.identity(), binding: binding.identity(), output, pending: Some(pending) })
}

// The operands the fused drain reads besides the chain's own slots.
struct CachedOperands<'e, 'ctx> {
    qkv: chain::Product,
    z: chain::DeviceOperand,
    w_alpha: &'e DeviceBuffer<'ctx>,
    w_beta: &'e DeviceBuffer<'ctx>,
    mixed: &'e DeviceBuffer<'ctx>,
}
impl<'a, 'ctx> RowEnv<'a, 'ctx> {
    fn cached_fused_row(
        &self,
        chain: &mut chain::Chain<'ctx>,
        mirror: &mut GdnStateMirror<'ctx>,
        prior: &GdnPrior,
        (txn, projection): (
            &QwenStepTxn<'_, '_>,
            Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
        ),
        (fused, mirror_next): (&mut GdnFusedT1<'ctx>, &mut Option<MirrorNext<'ctx>>),
    ) -> Result<(Box<[f32]>, Box<[f32]>)> {
        let ops = self.cached_operands(chain, txn, projection)?;
        let (row, next) = mirror.with_fused_candidate(prior, |resident_state, next_state| {
            chain.run_fused_row(fused, resident_state, next_state, self.cached_inputs(prior, &ops))
        })?;
        *mirror_next = Some(next);
        let (matrix, kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Out)?;
        let output = chain.project_out_device(matrix, kind, &row.normalized)?.into_values();
        validate_values(&output, 2560)?;
        Ok((row.next_history.into_values(), output))
    }
    fn cached_operands(
        &self,
        chain: &mut chain::Chain<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<CachedOperands<'_, 'ctx>> {
        let (w_alpha, w_beta) = self.fused_matrices()?;
        let qkv = if let Some(projection) = projection {
            // Closed actual producer import; the host-validated QKV product is unchanged.
            chain.import_projected_qkv(projection, self.binding, self.cache, txn, self.layer, self.input)?
        } else {
            self.project(chain, GdnMatrixRole::Qkv)?
        };
        // The same device activation serves Z (a GEMV) and the fused alpha/beta kernel (`mixed`).
        let mixed = self.input_lease.buffer(
            &self.binding.identity(),
            self.context,
            self.layer.get(),
            GdnMatrixRole::Z,
            self.input.mixed(),
        )?;
        let (z_matrix, z_kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Z)?;
        // Z stays on device; the closed program scans it before any consumer reads it.
        let z = chain.project_device(z_matrix, z_kind, mixed, Role::Z)?;
        Ok(CachedOperands { qkv, z, w_alpha, w_beta, mixed })
    }
    // The Original `fused_gdn_ab` reads the raw BF16 alpha / beta bytes: refuse any other stored kind.
    fn fused_matrices(&self) -> Result<(&'a DeviceBuffer<'ctx>, &'a DeviceBuffer<'ctx>)> {
        let (w_alpha, alpha_kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Alpha)?;
        let (w_beta, beta_kind) = self.cache.gdn_matrix(self.resident, GdnMatrixRole::Beta)?;
        if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(Stage::Gdn));
        }
        Ok((w_alpha, w_beta))
    }
    fn cached_inputs<'o>(&'o self, prior: &'o GdnPrior, ops: &'o CachedOperands<'o, 'ctx>) -> FusedInputs<'o, 'ctx> {
        FusedInputs {
            qkv: &ops.qkv,
            z: &ops.z,
            prior_history: prior.history(),
            mixed: ops.mixed,
            w_alpha: ops.w_alpha,
            w_beta: ops.w_beta,
            conv_weights: self.aux[0],
            dt: self.aux[1],
            a: self.aux[2],
            gamma: self.aux[3],
            epsilon: self.weights.epsilon(),
        }
    }
}
