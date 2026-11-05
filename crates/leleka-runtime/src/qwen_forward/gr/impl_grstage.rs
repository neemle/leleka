//! Moved out of the parent module by STRA-338: impl GrStage.

#[allow(unused_imports)]
use super::*;


impl GrStage {
    pub(in super::super) fn apply<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        let input = txn.input()?;
        txn.validate_input(input.token(), input.position())?;
        txn.validate_binding(input.binding_identity())?;
        // This entry consumes the initial embedding capability. Later layers
        // must consume an injected residual from their preceding FFN stage.
        if layer.get() != 0 {
            return Err(Error::IdentityMismatch);
        }
        let identity = TokenLayer::new(input.token(), input.position(), layer);
        Self::read(
            binding,
            GrRole::Attention(layer.get()),
            identity,
            input.streams().values(),
            txn,
            cache,
        )
    }

    pub(in super::super) fn read_ffn<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        residual.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        residual
            .identity
            .validate(txn.token(), txn.position(), layer)?;
        Self::read(
            binding,
            GrRole::Ffn(layer.get()),
            residual.identity,
            residual.streams(),
            txn,
            cache,
        )
    }

    pub(in super::super) fn read_attention<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        validate_layer(layer, binding.layer_count())?;
        // Layer one must consume the PLE producer's updated streams. Using
        // the previous FFN residual here would silently omit the PLE block.
        if layer.get() == 1 {
            return Err(Error::IdentityMismatch);
        }
        let previous = layer.get().checked_sub(1).ok_or(Error::IdentityMismatch)?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(previous))?;
        let previous_layer = LayerId::new(
            u64::from(previous),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        residual
            .identity
            .validate(txn.token(), txn.position(), previous_layer)?;
        Self::read(
            binding,
            GrRole::Attention(layer.get()),
            TokenLayer::new(txn.token(), txn.position(), layer),
            residual.streams(),
            txn,
            cache,
        )
    }

    pub(in super::super) fn read_attention_after_ple<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        ple: &PleReady,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        if layer.get() != 1 {
            return Err(Error::IdentityMismatch);
        }
        ple.validate_origin(&binding.identity())?;
        ple.identity()
            .validate(txn.token(), txn.position(), layer)?;
        Self::read(
            binding,
            GrRole::Attention(1),
            ple.identity(),
            ple.streams(),
            txn,
            cache,
        )
    }

    pub(super) fn read<'cache, 'ctx>(
        binding: &ModelBinding,
        role: GrRole,
        identity: TokenLayer,
        streams: &[f32],
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(identity.token(), identity.position())?;
        validate_layer(identity.layer(), binding.layer_count())?;
        diagnose(GrPhase::Inputs, validate_streams(streams))?;
        let context = txn.cuda_context()?;
        admit_budget(context, READ_DEVICE_BYTES)?;
        let resident = cache.map(|c| c.gr(binding, role)).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(diagnose(
                GrPhase::Weights,
                binding.gr_weights(role).map_err(binding_error),
            )?)
        };
        if !weights.matches(&binding.identity(), role) {
            return Err(Error::IdentityMismatch);
        }
        let gpu = cache
            .zip(resident)
            .map(|(c, r)| c.gr_buffers(r))
            .transpose()?;
        let mut scratch = cache.map(|c| c.gr_scratch(binding, context)).transpose()?;
        let candidate = if let Some(slot) = scratch.as_mut() {
            slot.write(&binding.identity(), context, streams)?;
            read_cached_cuda(
                context,
                weights.epsilon(),
                weights.inject().is_some(),
                slot,
                gpu.ok_or(Error::IdentityMismatch)?,
            )?
        } else {
            read_cuda(context, &weights, streams, false, gpu)?
        };
        let inject = candidate.inject.ok_or(Error::InvalidDimension)?;
        let mut saved = Vec::new();
        saved
            .try_reserve_exact(streams.len())
            .map_err(|_| Error::InputAllocation)?;
        saved.extend_from_slice(streams);
        Ok(GrRead {
            ready: ResidualReady {
                identity,
                binding: binding.identity(),
                role,
                streams: saved.into_boxed_slice(),
                mixed: candidate.mixed,
                inject,
            },
            scratch,
            injected: false,
        })
    }

    pub(in super::super) fn final_mix(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<Box<[f32]>> {
        txn.validate_binding(&binding.identity())?;
        let last = binding
            .layer_count()
            .checked_sub(1)
            .ok_or(Error::InvalidDimension)?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(last))?;
        validate_layer(residual.identity.layer(), binding.layer_count())?;
        residual
            .identity
            .validate(txn.token(), txn.position(), residual.identity.layer())?;
        diagnose(GrPhase::Inputs, validate_streams(residual.streams()))?;
        let context = txn.cuda_context()?;
        Self::final_mix_values(binding,context,residual.streams(),cache)
    }

    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn final_mix_original_prompt(
        binding:&ModelBinding,completed:&super::super::prompt_device_rows::PromptDeviceFinal,
        txn:&super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,cache:&DenseWeightCache<'_>,
    )->Result<Box<[f32]>>{
        txn.validate_final(completed)?;
        let streams=completed.streams()?;
        diagnose(GrPhase::Inputs,validate_streams(streams))?;
        Self::final_mix_values(binding,txn.context()?,streams,Some(cache))
    }

    pub(super) fn final_mix_values(binding:&ModelBinding,context:&Context<'_>,streams:&[f32],
        cache:Option<&DenseWeightCache<'_>>)->Result<Box<[f32]>> {
        admit_budget(context, READ_DEVICE_BYTES)?;
        let resident = cache.map(|c| c.gr(binding, GrRole::Final)).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(diagnose(
                GrPhase::Weights,
                binding.gr_weights(GrRole::Final).map_err(binding_error),
            )?)
        };
        if !weights.matches(&binding.identity(), GrRole::Final) || weights.inject().is_some() {
            return Err(Error::IdentityMismatch);
        }
        let gpu = cache
            .zip(resident)
            .map(|(c, r)| c.gr_buffers(r))
            .transpose()?;
        let candidate = read_cuda(context, &weights, streams, true, gpu)?;
        if candidate.inject.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(candidate.mixed)
    }

    pub(in super::super) fn inject(
        binding: &ModelBinding,
        owner: &mut GrRead<'_, '_>,
        block_out: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<InjectedResidual> {
        if owner.injected {
            return Err(Error::IdentityMismatch);
        }
        let read = &owner.ready;
        txn.validate_binding(&binding.identity())?;
        if !read.binding.matches(&binding.identity())
            || !matches!(read.role, GrRole::Attention(layer) | GrRole::Ffn(layer) if layer == read.identity.layer().get())
        {
            return Err(Error::IdentityMismatch);
        }
        read.identity
            .validate(txn.token(), txn.position(), read.identity.layer())?;
        if block_identity != read.identity {
            return Err(Error::IdentityMismatch);
        }
        validate_values(block_out, 2560)?;
        validate_streams(&read.streams)?;
        validate_values(&read.inject, 4)?;
        let context = txn.cuda_context()?;
        owner.injected = true;
        if let Some(scratch) = owner.scratch.as_ref() {
            if !scratch.binding.matches(&read.binding) {
                return Err(Error::IdentityMismatch);
            }
            scratch.buffer(context)?;
            let read = &owner.ready;
            let values = inject_cached_cuda(context, scratch, block_out, &read.inject)?;
            return InjectedResidual::from_candidates(
                read.identity,
                read.binding.clone(),
                read.role,
                values,
            );
        }
        admit_budget(context, 2 * 40960 + 10240 + 16)?;
        let residual = upload_f32(context, &read.streams)?;
        let output = upload_f32(context, block_out)?;
        let inject = upload_f32(context, &read.inject)?;
        let mut candidate = context.allocate(40960).map_err(driver_error)?;
        context
            .gr_inject_residual_f32(&residual, &output, &inject, &mut candidate)
            .map_err(driver_error)?;
        let values = download_f32(&candidate, 10240)?;
        for buffer in [candidate, inject, output, residual] {
            buffer.release().map_err(driver_error)?;
        }
        InjectedResidual::from_candidates(read.identity, read.binding.clone(), read.role, values)
    }
}
