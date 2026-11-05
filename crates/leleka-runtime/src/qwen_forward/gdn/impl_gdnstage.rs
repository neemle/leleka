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
            return Self::step_chunk_fused(binding, layer, input, txn, cache,
                owner, row, program, projection);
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
