//! Single-row entry points of the GR stage: `apply` for layer 0, the attention and FFN reads, the final mix and the
//! injection of a block output into the residual streams. Each entry validates origin, layer and transaction before
//! touching the device; the result is a read capability or an `InjectedResidual`.

use super::super::dense_weight_cache::GrResident;
use super::{
    Context, DenseWeightCache, DeviceBuffer, Dimension, Error, GrPhase, GrRead, GrRole, GrScratch, GrStage, GrWeights,
    InjectedResidual, LayerId, ModelBinding, PleReady, QwenStepTxn, READ_DEVICE_BYTES, ReadCandidate, ResidualReady,
    Result, TokenLayer, admit_budget, binding_error, diagnose, download_f32, driver_error, inject_cached_cuda,
    read_cached_cuda, read_cuda, upload_f32, validate_layer, validate_streams, validate_values,
};

/// What one GR read consumes: the residual role being read, whose token/layer it belongs to and its streams.
pub(super) struct GrReadSource<'streams> {
    role: GrRole,
    identity: TokenLayer,
    streams: &'streams [f32],
}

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
        let source = GrReadSource { role: GrRole::Attention(layer.get()), identity, streams: input.streams().values() };
        Self::read(binding, source, txn, cache)
    }

    pub(in super::super) fn read_ffn<'cache, 'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        residual.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        residual.identity.validate(txn.token(), txn.position(), layer)?;
        let source =
            GrReadSource { role: GrRole::Ffn(layer.get()), identity: residual.identity, streams: residual.streams() };
        Self::read(binding, source, txn, cache)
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
        let previous_layer = LayerId::new(u64::from(previous), Dimension::new(u64::from(binding.layer_count()))?)?;
        residual.identity.validate(txn.token(), txn.position(), previous_layer)?;
        let source = GrReadSource {
            role: GrRole::Attention(layer.get()),
            identity: TokenLayer::new(txn.token(), txn.position(), layer),
            streams: residual.streams(),
        };
        Self::read(binding, source, txn, cache)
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
        ple.identity().validate(txn.token(), txn.position(), layer)?;
        let source = GrReadSource { role: GrRole::Attention(1), identity: ple.identity(), streams: ple.streams() };
        Self::read(binding, source, txn, cache)
    }

    pub(super) fn read<'cache, 'ctx>(
        binding: &ModelBinding,
        source: GrReadSource<'_>,
        txn: &mut QwenStepTxn,
        cache: Option<&'cache DenseWeightCache<'ctx>>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        let GrReadSource { role, identity, streams } = source;
        let context = Self::admit_read(binding, identity, streams, txn)?;
        let resident = cache.map(|c| c.gr(binding, role)).transpose()?;
        let weights = resolve_gr_weights(binding, role, resident)?;
        let gpu = cache.zip(resident).map(|(c, r)| c.gr_buffers(r)).transpose()?;
        let mut scratch = cache.map(|c| c.gr_scratch(binding, context)).transpose()?;
        let candidate = read_candidate(binding, context, (&weights, streams), scratch.as_deref_mut(), gpu)?;
        let inject = candidate.inject.ok_or(Error::InvalidDimension)?;
        let saved = copy_streams(streams)?;
        Ok(GrRead {
            ready: ResidualReady {
                identity,
                binding: binding.identity(),
                role,
                streams: saved,
                mixed: candidate.mixed,
                inject,
            },
            scratch,
            injected: false,
        })
    }

    fn admit_read<'t>(
        binding: &ModelBinding,
        identity: TokenLayer,
        streams: &[f32],
        txn: &'t QwenStepTxn,
    ) -> Result<&'t Context<'t>> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(identity.token(), identity.position())?;
        validate_layer(identity.layer(), binding.layer_count())?;
        diagnose(GrPhase::Inputs, validate_streams(streams))?;
        let context = txn.cuda_context()?;
        admit_budget(context, READ_DEVICE_BYTES)?;
        Ok(context)
    }

    pub(in super::super) fn final_mix(
        binding: &ModelBinding,
        residual: &InjectedResidual,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<Box<[f32]>> {
        txn.validate_binding(&binding.identity())?;
        let last = binding.layer_count().checked_sub(1).ok_or(Error::InvalidDimension)?;
        residual.validate_origin(&binding.identity(), GrRole::Ffn(last))?;
        validate_layer(residual.identity.layer(), binding.layer_count())?;
        residual.identity.validate(txn.token(), txn.position(), residual.identity.layer())?;
        diagnose(GrPhase::Inputs, validate_streams(residual.streams()))?;
        let context = txn.cuda_context()?;
        Self::final_mix_values(binding, context, residual.streams(), cache)
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn final_mix_original_prompt(
        binding: &ModelBinding,
        completed: &super::super::prompt_device_rows::PromptDeviceFinal,
        txn: &super::super::session::original_prompt::OriginalPromptTxn<'_, '_>,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Box<[f32]>> {
        txn.validate_final(completed)?;
        let streams = completed.streams()?;
        diagnose(GrPhase::Inputs, validate_streams(streams))?;
        Self::final_mix_values(binding, txn.context()?, streams, Some(cache))
    }

    pub(super) fn final_mix_values(
        binding: &ModelBinding,
        context: &Context<'_>,
        streams: &[f32],
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<Box<[f32]>> {
        admit_budget(context, READ_DEVICE_BYTES)?;
        let resident = cache.map(|c| c.gr(binding, GrRole::Final)).transpose()?;
        let weights = resolve_gr_weights(binding, GrRole::Final, resident)?;
        if weights.inject().is_some() {
            return Err(Error::IdentityMismatch);
        }
        let gpu = cache.zip(resident).map(|(c, r)| c.gr_buffers(r)).transpose()?;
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
        check_injection_origin(binding, read, txn)?;
        if block_identity != read.identity {
            return Err(Error::IdentityMismatch);
        }
        validate_values(block_out, 2560)?;
        validate_streams(&read.streams)?;
        validate_values(&read.inject, 4)?;
        let context = txn.cuda_context()?;
        owner.injected = true;
        if let Some(scratch) = owner.scratch.as_ref() {
            return inject_through_scratch(&owner.ready, scratch, context, block_out);
        }
        inject_uploaded(&owner.ready, context, block_out)
    }
}

fn copy_streams(streams: &[f32]) -> Result<Box<[f32]>> {
    let mut saved = Vec::new();
    saved.try_reserve_exact(streams.len()).map_err(|_| Error::InputAllocation)?;
    saved.extend_from_slice(streams);
    Ok(saved.into_boxed_slice())
}

fn resolve_gr_weights(
    binding: &ModelBinding,
    role: GrRole,
    resident: Option<&GrResident>,
) -> Result<std::rc::Rc<GrWeights>> {
    let weights = if let Some(r) = resident {
        r.weights.clone()
    } else {
        std::rc::Rc::new(diagnose(GrPhase::Weights, binding.gr_weights(role).map_err(binding_error))?)
    };
    if !weights.matches(&binding.identity(), role) {
        return Err(Error::IdentityMismatch);
    }
    Ok(weights)
}

fn read_candidate(
    binding: &ModelBinding,
    context: &Context<'_>,
    (weights, streams): (&GrWeights, &[f32]),
    scratch: Option<&mut GrScratch<'_>>,
    gpu: Option<[Option<&DeviceBuffer<'_>>; 4]>,
) -> Result<ReadCandidate> {
    if let Some(slot) = scratch {
        slot.write(&binding.identity(), context, streams)?;
        return read_cached_cuda(
            context,
            weights.epsilon(),
            weights.inject().is_some(),
            slot,
            gpu.ok_or(Error::IdentityMismatch)?,
        );
    }
    read_cuda(context, weights, streams, false, gpu)
}

fn check_injection_origin(binding: &ModelBinding, read: &ResidualReady, txn: &QwenStepTxn) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    if !read.binding.matches(&binding.identity())
        || !matches!(read.role, GrRole::Attention(layer) | GrRole::Ffn(layer) if layer == read.identity.layer().get())
    {
        return Err(Error::IdentityMismatch);
    }
    read.identity.validate(txn.token(), txn.position(), read.identity.layer())
}

fn inject_through_scratch(
    read: &ResidualReady,
    scratch: &GrScratch<'_>,
    context: &Context<'_>,
    block_out: &[f32],
) -> Result<InjectedResidual> {
    if !scratch.binding.matches(&read.binding) {
        return Err(Error::IdentityMismatch);
    }
    scratch.buffer(context)?;
    let values = inject_cached_cuda(context, scratch, block_out, &read.inject)?;
    InjectedResidual::from_candidates(read.identity, read.binding.clone(), read.role, values)
}

fn inject_uploaded(read: &ResidualReady, context: &Context<'_>, block_out: &[f32]) -> Result<InjectedResidual> {
    admit_budget(context, 2 * 40960 + 10240 + 16)?;
    let residual = upload_f32(context, &read.streams)?;
    let output = upload_f32(context, block_out)?;
    let inject = upload_f32(context, &read.inject)?;
    let mut candidate = context.allocate(40960).map_err(driver_error)?;
    context.gr_inject_residual_f32(&residual, &output, &inject, &mut candidate).map_err(driver_error)?;
    let values = download_f32(&candidate, 10240)?;
    for buffer in [candidate, inject, output, residual] {
        buffer.release().map_err(driver_error)?;
    }
    InjectedResidual::from_candidates(read.identity, read.binding.clone(), read.role, values)
}
