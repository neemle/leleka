//! Moved out of the parent module by STRA-338: impl GdnStage.

#[allow(unused_imports)]
use super::*;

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
        row: super::super::session::chunk::GdnChunkRow,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, 'ctx>>,
    ) -> Result<chunk_producer::ChunkReady> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if cache.has_native_qsa() {
            let program = cache.native_gdn_fused(binding, txn.cuda_context()?)?;
            return Self::step_chunk_fused(binding, layer, input, txn, cache, owner, row, program, projection);
        }
        Self::step_chunk(binding, layer, input, txn, cache, owner, row, projection)
    }
    pub(in super::super) fn step(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<GdnReady> {
        Self::step_impl(binding, layer, input, prior, txn, cache, None)
    }
    pub(in super::super) fn step_projected(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        projection: &mut super::super::q6_attention_columns::ProjectionRow<'_, '_>,
    ) -> Result<GdnReady> {
        Self::step_impl(binding, layer, input, prior, txn, Some(cache), Some(projection))
    }
    pub(super) fn step_impl(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        prior: &GdnPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
        projection: Option<&mut super::super::q6_attention_columns::ProjectionRow<'_, '_>>,
    ) -> Result<GdnReady> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(cache) = cache.filter(|cache| cache.has_native_qsa()) {
            let owner = cache.native_gdn_fused(binding, txn.cuda_context()?)?;
            let mut fused = owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            return Self::step_fused(binding, layer, input, prior, txn, cache, &mut fused, projection);
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gdn);
        Self::validate_step_inputs(binding, layer, input, prior, txn)?;
        let context = txn.cuda_context()?;
        preflight_budget(context.budget_bytes(), context.allocated_bytes())?;
        if let Some(cache) = cache {
            return step_cached(binding, layer, input, prior, context, cache, txn, projection);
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
        let qkv = project(context, binding, weights, GdnMatrixRole::Qkv, mixed, None, None)?;
        let (history, h) = convolve(context, prior.history(), &qkv, weights.conv(), None)?;
        let qk = normalize_qk(context, &h, weights.epsilon())?;
        let alpha = project(context, binding, weights, GdnMatrixRole::Alpha, mixed, None, None)?;
        let beta_raw = project(context, binding, weights, GdnMatrixRole::Beta, mixed, None, None)?;
        let (gate, beta) = gates(context, &alpha, &beta_raw, weights.dt(), weights.a(), None)?;
        let pair = recur(context, prior.values(), &qk[..2048], &qk[2048..4096], &h[4096..], &gate, &beta)?;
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
        let z = project(context, binding, &weights, GdnMatrixRole::Z, mixed, None, None)?;
        let normalized = out_norm(context, &readout, &z, weights.norm(), weights.epsilon(), None)?;
        let output = project(context, binding, &weights, GdnMatrixRole::Out, &normalized, None, None)?;
        validate_values(&output, 2560)?;
        let pending = GdnPending::new(prior, input.identity(), state, history)?;
        Ok(GdnReady { identity: input.identity(), binding: binding.identity(), output, pending: Some(pending) })
    }
}
