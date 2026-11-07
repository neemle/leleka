//! Private experimental attention-injection -> FFN GR device handoff.
//! The actual finite host witness remains canonical; only its duplicate H2D
//! is removed. No device-only host proof or changed arithmetic is introduced.
use super::read_cached_cuda_fn::borrow_injection;
use super::*;
impl GrStage {
    /// Root's genuine attention row proofs have all completed before this
    /// call. Blocks carry the actual same-bank row coupling; device candidate
    /// is retained directly into the complete FFN read, not reconstructed.
    pub(in crate::qwen_forward) fn inject_micro_attention_ffn<'ctx>(
        binding: &ModelBinding,
        mut bank: GrMicroAttentionBank<'ctx>,
        blocks: Vec<GrMicroAttentionBlock>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<Vec<DetachedGrRead>> {
        let (context, layer, failed) = admit_ffn_injection(binding, &bank, &blocks, cache)?;
        let values = collect_block_values(&bank, &blocks)?;
        let resident = cache.gr(binding, GrRole::Ffn(layer.get()))?;
        if !resident.weights.matches(&binding.identity(), GrRole::Ffn(layer.get())) {
            return Err(Error::IdentityMismatch);
        }
        let weights = cache.gr_buffers(resident)?.map(|w| w.ok_or(Error::IdentityMismatch));
        let mut device = bank.device.take().ok_or(Error::IdentityMismatch)?;
        let env = FfnInjection { binding, cache, context, layer, failed: &failed };
        let result = env.inject_and_read(&mut device, (&values, &bank.rows), (weights, resident.weights.epsilon()));
        if device.is_failed() {
            failed.set(true);
        }
        // All genuine actual output owners release BEFORE row capabilities
        // leave this function; any primary error wins over release failures.
        let cleanup = device.close().map_err(batch_chunk::micro_driver_error);
        if cleanup.is_err() {
            failed.set(true);
        }
        result.and_then(|rows| cleanup.map(|()| rows))
    }
}

fn admit_ffn_injection<'ctx>(
    binding: &ModelBinding,
    bank: &GrMicroAttentionBank<'ctx>,
    blocks: &[GrMicroAttentionBlock],
    cache: &DenseWeightCache<'ctx>,
) -> Result<(&'ctx Context<'ctx>, LayerId, Rc<Cell<bool>>)> {
    let context = cache.retained_context(binding, bank.context)?;
    if !bank.binding.matches(&binding.identity())
        || bank.failed.get()
        || blocks.len() != bank.rows.len()
        || !(1..=64).contains(&blocks.len())
    {
        return Err(Error::IdentityMismatch);
    }
    let layer = bank.rows[0].layer();
    if bank.role != GrRole::Attention(layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    let failed = cache.transport_failure_flag(binding, context)?;
    if !Rc::ptr_eq(&failed, &bank.failed) {
        return Err(Error::IdentityMismatch);
    }
    Ok((context, layer, failed))
}

fn collect_block_values(bank: &GrMicroAttentionBank<'_>, blocks: &[GrMicroAttentionBlock]) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(blocks.len() * 2560).map_err(|_| Error::InputAllocation)?;
    for (index, block) in blocks.iter().enumerate() {
        if !Rc::ptr_eq(&bank.owner, &block.owner) || block.identity != bank.rows[index] {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&block.block, 2560)?;
        values.extend_from_slice(&block.block);
    }
    Ok(values)
}

type FfnWeights<'c, 'ctx> = [Result<&'c DeviceBuffer<'ctx>>; 4];
// What the injected FFN read needs besides the device owner.
struct FfnInjection<'a, 'ctx> {
    binding: &'a ModelBinding,
    cache: &'a DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    failed: &'a Rc<Cell<bool>>,
}
impl<'a, 'ctx> FfnInjection<'a, 'ctx> {
    fn inject_and_read(
        &self,
        device: &mut batch_chunk::GrMicroDevice<'ctx>,
        (values, rows): (&[f32], &[TokenLayer]),
        (weights, epsilon): (FfnWeights<'_, 'ctx>, f32),
    ) -> Result<Vec<DetachedGrRead>> {
        // Full original canonical host streams are read once from the
        // actual injection bank, while its device owner stays resident.
        let streams = self.inject_streams(device, values)?;
        validate_values(&streams, rows.len() * 10240)?;
        let next = self.read_ffn(device, weights, epsilon)?;
        validate_values(&next.mixed, rows.len() * 2560)?;
        validate_values(&next.inject, rows.len() * 4)?;
        self.detach_ffn_rows(rows, &streams, &next)
    }
    fn inject_streams(&self, device: &mut batch_chunk::GrMicroDevice<'ctx>, values: &[f32]) -> Result<Box<[f32]>> {
        if matches!(&*device, batch_chunk::GrMicroDevice::Native(_)) {
            device.inject_native(self.binding, self.cache, self.context, values)
        } else {
            device.inject(values).map_err(batch_chunk::micro_driver_error)
        }
    }
    fn read_ffn(
        &self,
        device: &mut batch_chunk::GrMicroDevice<'ctx>,
        [gamma, down, up, inject]: FfnWeights<'_, 'ctx>,
        epsilon: f32,
    ) -> Result<leleka_cuda_driver::GrMicroValues> {
        if matches!(&*device, batch_chunk::GrMicroDevice::Native(_)) {
            device.read_native(self.binding, self.cache, self.context, [gamma?, down?, up?, inject?], epsilon)
        } else {
            device.read([gamma?, down?, up?, inject?], epsilon).map_err(batch_chunk::micro_driver_error)
        }
    }
    fn detach_ffn_rows(
        &self,
        rows: &[TokenLayer],
        streams: &[f32],
        next: &leleka_cuda_driver::GrMicroValues,
    ) -> Result<Vec<DetachedGrRead>> {
        let mut detached = Vec::new();
        detached.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, identity) in rows.iter().copied().enumerate() {
            detached.push(DetachedGrRead::from_micro_ready(
                ResidualReady {
                    identity,
                    binding: self.binding.identity(),
                    role: GrRole::Ffn(self.layer.get()),
                    streams: batch_chunk::save_micro_values(&streams[index * 10240..(index + 1) * 10240], 10240)?,
                    mixed: batch_chunk::save_micro_values(&next.mixed[index * 2560..(index + 1) * 2560], 2560)?,
                    inject: next.inject[index * 4..(index + 1) * 4].try_into().map_err(|_| Error::InvalidDimension)?,
                },
                Rc::clone(self.failed),
            ));
        }
        self.cache.retained_context(self.binding, self.context)?;
        Ok(detached)
    }
}

// No caller can assemble an association from unrelated host/device values.
// Both fields originate in one actual injection below, and the exclusive
// actor scratch lease survives through the immediate FFN read.
pub(in crate::qwen_forward) struct RetainedAttentionInjection<'cache, 'ctx> {
    actual: InjectedResidual,
    transaction: Rc<()>,
    scratch: RefMut<'cache, GrScratch<'ctx>>,
}

/// Private ownership move, not a copy or public buffer admission API. The
/// candidate is produced on this same context immediately before this call.
fn replace_residual_buffer<'ctx>(
    old: &mut Option<DeviceBuffer<'ctx>>,
    candidate: &mut Option<DeviceBuffer<'ctx>>,
) -> Result<()> {
    if old.as_ref().is_none_or(|b| b.len() != 40960) || candidate.as_ref().is_none_or(|b| b.len() != 40960) {
        return Err(Error::InvalidDimension);
    }
    std::mem::swap(old, candidate);
    Ok(())
}

// Runtime and the narrow installed fixture use this same producer/ownership
// path. Association with binding/row/role/transaction remains above this private
// numerical helper; the helper cannot mint any model/session capability.
pub(super) fn inject_replace_residual<'ctx>(
    scratch: &mut GrScratch<'ctx>,
    context: &'ctx Context<'ctx>,
    streams: &[f32],
    block: &[f32],
    inject: &[f32; 4],
) -> Result<Box<[f32]>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
    admit_residual_replacement(scratch, context, streams, block, inject)?;
    let mut owned = borrow_injection(&scratch.injection)?;
    let [output, injection, candidate] = &mut *owned;
    let failed = scratch.failed.clone();
    let residual = scratch.residual.as_mut().ok_or(Error::CudaExecution)?;
    let result = swap_residual(context, (output, injection, candidate, residual), (block, inject), &failed);
    if matches!(result, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    result
}

fn admit_residual_replacement(
    scratch: &mut GrScratch<'_>,
    context: &Context<'_>,
    streams: &[f32],
    block: &[f32],
    inject: &[f32; 4],
) -> Result<()> {
    validate_streams(streams)?;
    validate_values(block, 2560)?;
    validate_values(inject, 4)?;
    scratch.buffer(context)?;
    admit_budget(context, 40960 + 10240 + 16)?;
    // Validate every private lease before changing the current actor input.
    // The exclusive whole-scratch owner prevents a competing row between
    // this preflight and the disjoint injection lease below.
    scratch.validate_outputs()?;
    scratch.write(&scratch.binding.clone(), context, streams)
}

fn swap_residual<'c>(
    context: &Context<'_>,
    (output, injection, candidate, residual): (
        &mut DeviceBuffer<'c>,
        &mut DeviceBuffer<'c>,
        &mut DeviceBuffer<'c>,
        &mut DeviceBuffer<'c>,
    ),
    (block, inject): (&[f32], &[f32; 4]),
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    copy_cached_f32(output, block, failed)?;
    copy_cached_f32(injection, inject, failed)?;
    context.gr_inject_residual_f32(residual, output, injection, candidate).map_err(driver_error)?;
    let values = download_f32(candidate, 10240)?;
    // The actual finite output allocation replaces the actor input only
    // after its original readback has passed. No raw/caller view is minted.
    if residual.len() != 40960 || candidate.len() != 40960 {
        return Err(Error::InvalidDimension);
    }
    std::mem::swap(residual, candidate);
    Ok(values)
}

impl GrStage {
    pub(in crate::qwen_forward) fn inject_detached_read_ffn<'cache, 'ctx>(
        binding: &ModelBinding,
        read: &DetachedGrRead,
        block: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
        cache: &'cache DenseWeightCache<'ctx>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        let retained = Self::inject_retained(binding, read, block, block_identity, txn, cache)?;
        Self::read_retained_ffn(binding, retained, txn, cache)
    }

    pub(in crate::qwen_forward) fn inject_retained<'cache, 'ctx>(
        binding: &ModelBinding,
        read: &DetachedGrRead,
        block: &[f32],
        block_identity: TokenLayer,
        txn: &mut QwenStepTxn,
        cache: &'cache DenseWeightCache<'ctx>,
    ) -> Result<RetainedAttentionInjection<'cache, 'ctx>> {
        read.retained_handoff_available()?;
        let ready = read.ready();
        check_retained_origin(binding, ready, (block, block_identity), txn)?;
        let (context, mut scratch) = lease_retained_scratch(binding, read, txn, cache)?;
        let transaction = txn.residual_handoff_owner()?;
        let values = inject_replace_residual(&mut scratch, context, &ready.streams, block, &ready.inject)?;
        let actual = InjectedResidual::from_candidates(ready.identity, ready.binding.clone(), ready.role, values)?;
        txn.validate_binding(&binding.identity())?;
        actual.identity.validate(txn.token(), txn.position(), ready.identity.layer())?;
        Ok(RetainedAttentionInjection { actual, transaction, scratch })
    }

    pub(in crate::qwen_forward) fn read_retained_ffn<'cache, 'ctx>(
        binding: &ModelBinding,
        retained: RetainedAttentionInjection<'cache, 'ctx>,
        txn: &mut QwenStepTxn,
        cache: &'cache DenseWeightCache<'ctx>,
    ) -> Result<GrRead<'cache, 'ctx>> {
        let RetainedAttentionInjection { actual, transaction, scratch } = retained;
        check_retained_actual(binding, &actual, &transaction, txn)?;
        let identity = actual.identity;
        let layer = identity.layer();
        let context = admit_retained_read(binding, &scratch, txn, cache)?;
        let role = GrRole::Ffn(layer.get());
        let candidate = read_retained_candidate(binding, cache, context, role, &scratch)?;
        let inject = candidate.inject.ok_or(Error::InvalidDimension)?;
        txn.validate_binding(&binding.identity())?;
        identity.validate(txn.token(), txn.position(), layer)?;
        Ok(GrRead {
            ready: ResidualReady {
                identity,
                binding: actual.binding,
                role,
                streams: actual.streams,
                mixed: candidate.mixed,
                inject,
            },
            scratch: Some(scratch),
            injected: false,
        })
    }
}

fn check_retained_origin(
    binding: &ModelBinding,
    ready: &ResidualReady,
    (block, block_identity): (&[f32], TokenLayer),
    txn: &QwenStepTxn,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    ready.validate_origin(&binding.identity(), GrRole::Attention(ready.identity.layer().get()))?;
    ready.identity.validate(txn.token(), txn.position(), ready.identity.layer())?;
    if ready.identity != block_identity {
        return Err(Error::IdentityMismatch);
    }
    validate_streams(&ready.streams)?;
    validate_values(block, 2560)?;
    validate_values(&ready.inject, 4)
}

// The retained context, its transport flag and the exclusive actor scratch, claimed for this one handoff.
fn lease_retained_scratch<'cache, 'ctx>(
    binding: &ModelBinding,
    read: &DetachedGrRead,
    txn: &QwenStepTxn,
    cache: &'cache DenseWeightCache<'ctx>,
) -> Result<(&'ctx Context<'ctx>, RefMut<'cache, GrScratch<'ctx>>)> {
    let ready = read.ready();
    let context = cache.retained_context(binding, txn.cuda_context()?)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    read.validate_retained_transport(&failed)?;
    let scratch = cache.gr_scratch(binding, context)?;
    check_scratch_owner(&scratch, context, (ready, &failed))?;
    // Preserve admission reserve; all eleven actor buffers are eager.
    admit_budget(context, 40960 + 10240 + 16)?;
    read.claim_retained_handoff(&failed)?;
    Ok((context, scratch))
}

// The scratch is eager on this context and belongs to the handoff's binding and transport flag.
fn check_scratch_owner(
    scratch: &GrScratch<'_>,
    context: &Context<'_>,
    (ready, failed): (&ResidualReady, &Rc<Cell<bool>>),
) -> Result<()> {
    scratch.buffer(context)?;
    if !scratch.binding.matches(&ready.binding) || !Rc::ptr_eq(&scratch.failed, failed) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

fn check_retained_actual(
    binding: &ModelBinding,
    actual: &InjectedResidual,
    transaction: &Rc<()>,
    txn: &mut QwenStepTxn,
) -> Result<()> {
    if !Rc::ptr_eq(transaction, &txn.residual_handoff_owner()?) {
        return Err(Error::IdentityMismatch);
    }
    let identity = actual.identity;
    let layer = identity.layer();
    actual.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    identity.validate(txn.token(), txn.position(), layer)?;
    txn.validate_binding(&binding.identity())?;
    validate_layer(layer, binding.layer_count())?;
    diagnose(GrPhase::Inputs, validate_streams(actual.streams()))
}

fn admit_retained_read<'ctx>(
    binding: &ModelBinding,
    scratch: &GrScratch<'ctx>,
    txn: &QwenStepTxn,
    cache: &DenseWeightCache<'ctx>,
) -> Result<&'ctx Context<'ctx>> {
    let context = cache.retained_context(binding, txn.cuda_context()?)?;
    let failed = cache.transport_failure_flag(binding, context)?;
    if !scratch.binding.matches(&binding.identity()) || !Rc::ptr_eq(&scratch.failed, &failed) {
        return Err(Error::IdentityMismatch);
    }
    scratch.buffer(context)?;
    admit_budget(context, READ_DEVICE_BYTES)?;
    Ok(context)
}

fn read_retained_candidate(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'_>,
    context: &Context<'_>,
    role: GrRole,
    scratch: &GrScratch<'_>,
) -> Result<ReadCandidate> {
    let resident = cache.gr(binding, role)?;
    let weights = &resident.weights;
    if !weights.matches(&binding.identity(), role) {
        return Err(Error::IdentityMismatch);
    }
    let gpu = cache.gr_buffers(resident)?;
    // EXACT qualified norm/projection/Silu/gate/mix/finite-mask math. The
    // scratch already contains this producer: intentionally no write/H2D.
    read_cached_cuda(context, weights.epsilon(), weights.inject().is_some(), scratch, gpu)
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gr_retained_handoff_gpu.rs"]
mod installed;
