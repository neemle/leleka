//! The `GdnStage` step entry points of one token: pick the fused native owner, the cached chain or the uncached path.
//! Validates binding, layer, input origin and prior before any device work, then returns a `GdnReady` candidate.

use super::{
    BoundLayerKind, CandidatePair, Context, DenseWeightCache, DeviceChunkRow, Dimension, Error, GateHostOperands,
    GdnLayerInput, GdnMatrixRole, GdnPending, GdnPrior, GdnReady, GdnStage, GdnWeights, GrRole, LayerId, ModelBinding,
    OutNormScale, ProjectedQkvSource, ProjectionOperands, QwenStepTxn, RecurrenceOperands, ResidualReady, Result,
    binding_error, chunk_producer, convolve, gates, normalize_qk, out_norm, preflight_budget, project, recur,
    step_cached, validate_values,
};

impl GdnStage {
    /// Select the native program only from this model's actual eager owner.
    /// Every verification row uses the same program/generation; ordinary
    /// chunk rows retain their real state and separate candidate.
    pub(in crate::qwen_forward) fn step_chunk_selected<'ctx>(
        layer_input: GdnLayerInput<'_>,
        device_row: DeviceChunkRow<'_, 'ctx>,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'ctx>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<chunk_producer::ChunkReady> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if cache.has_native_qsa() {
            let program = cache.native_gdn_fused(layer_input.binding, txn.cuda_context()?)?;
            let source = ProjectedQkvSource { txn: &*txn, projection };
            return Self::step_chunk_fused(layer_input, device_row, cache, program, source);
        }
        let source = ProjectedQkvSource { txn: &*txn, projection };
        Self::step_chunk(layer_input, device_row, cache, source)
    }
    pub(in super::super) fn step(
        layer_input: GdnLayerInput<'_>,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<GdnReady> {
        Self::step_impl(layer_input, prior, txn, cache, None)
    }
    pub(in super::super) fn step_projected(
        layer_input: GdnLayerInput<'_>,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        projection: &mut super::super::q6_attention_columns::ProjectionRow<'_, '_>,
    ) -> Result<GdnReady> {
        Self::step_impl(layer_input, prior, txn, Some(cache), Some(projection))
    }
    pub(super) fn step_impl(
        layer_input: GdnLayerInput<'_>,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<GdnReady> {
        let GdnLayerInput { binding, layer, input } = layer_input;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(cache) = cache.filter(|cache| cache.has_native_qsa()) {
            let owner = cache.native_gdn_fused(binding, txn.cuda_context()?)?;
            let mut fused = owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            let source = ProjectedQkvSource { txn: &*txn, projection };
            return Self::step_fused(layer_input, prior, cache, &mut fused, source);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        Self::validate_step_inputs(binding, layer, input, prior, txn)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        if let Some(cache) = cache {
            return step_cached(layer_input, prior, cache, ProjectedQkvSource { txn: &*txn, projection });
        }
        if projection.is_some() {
            return Err(Error::IdentityMismatch);
        }
        // Reaching here means no cache: no resident weights, no mirror, no input lease and no aux buffers.
        Self::step_uncached(binding, layer, input, prior, context)
    }
    fn check_step_layer(binding: &ModelBinding, layer: LayerId, input: &ResidualReady) -> Result<()> {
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
    fn validate_step_inputs(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        Self::check_step_layer(binding, layer, input)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        txn.validate_gdn_prior(prior, layer)?;
        validate_values(input.mixed(), 2560)
    }
    fn uncached_recurrence(
        binding: &ModelBinding,
        weights: &GdnWeights,
        mixed: &[f32],
        prior: &GdnPrior,
        context: &Context<'_>,
    ) -> Result<(Box<[f32]>, CandidatePair)> {
        let qkv =
            project(context, ProjectionOperands::without_cache(binding, weights, GdnMatrixRole::Qkv, mixed), None)?;
        let (history, h) = convolve(context, prior.history(), &qkv, weights.conv(), None)?;
        let qk = normalize_qk(context, &h, weights.epsilon())?;
        let alpha =
            project(context, ProjectionOperands::without_cache(binding, weights, GdnMatrixRole::Alpha, mixed), None)?;
        let beta_raw =
            project(context, ProjectionOperands::without_cache(binding, weights, GdnMatrixRole::Beta, mixed), None)?;
        let gate_host = GateHostOperands { alpha: &alpha, beta: &beta_raw, dt: weights.dt(), a: weights.a() };
        let (gate, beta) = gates(context, gate_host, None)?;
        let operands =
            RecurrenceOperands { q: &qk[..2048], k: &qk[2048..4096], v: &h[4096..], gate: &gate, beta: &beta };
        let pair = recur(context, prior.values(), operands)?;
        Ok((history, pair))
    }
    fn step_uncached(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        context: &Context<'_>,
    ) -> Result<GdnReady> {
        let weights = std::rc::Rc::new(binding.gdn_weights(layer.get()).map_err(binding_error)?);
        let mixed = input.mixed();
        let (history, (state, readout)) = Self::uncached_recurrence(binding, &weights, mixed, prior, context)?;
        let z = project(context, ProjectionOperands::without_cache(binding, &weights, GdnMatrixRole::Z, mixed), None)?;
        let scale = OutNormScale { gamma: weights.norm(), resident: None, epsilon: weights.epsilon() };
        let normalized = out_norm(context, &readout, &z, scale)?;
        let out_operands = ProjectionOperands::without_cache(binding, &weights, GdnMatrixRole::Out, &normalized);
        let output = project(context, out_operands, None)?;
        validate_values(&output, 2560)?;
        let pending = GdnPending::new(prior, input.identity(), state, history)?;
        Ok(GdnReady { identity: input.identity(), binding: binding.identity(), output, pending: Some(pending) })
    }
}
