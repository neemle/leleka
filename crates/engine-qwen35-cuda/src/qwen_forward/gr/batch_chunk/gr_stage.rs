//! GR over one micro-window of rows: mint micro inputs (initial, after PLE, after FFN) and read the attention blocks
//! of every row in one device call. Checks that all rows are the next positions of one layer and that the bank,
//! binding and transaction agree; refusal closes the micro device.

use super::super::super::dense_weight_cache::GrResident;
use super::{
    Cell, Context, DenseWeightCache, DetachedGrRead, DeviceBuffer, Dimension, Error, GrBatchScope, GrMicroAttention,
    GrMicroAttentionBank, GrMicroAttentionBlock, GrMicroDevice, GrMicroInput, GrRole, GrStage, InjectedResidual,
    LayerId, MicroBlockRequest, ModelBinding, PleReady, QwenStepTxn, Rc, ResidualReady, Result, TokenLayer,
    micro_driver_error, save_micro_values, validate_layer, validate_values,
};

impl GrStage {
    pub(super) fn mint_micro_input(
        binding: &ModelBinding,
        layer: LayerId,
        streams: &[f32],
        identity: TokenLayer,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        identity.validate(txn.token(), txn.position(), layer)?;
        Ok(GrMicroInput {
            binding: binding.identity(),
            role: GrRole::Attention(layer.get()),
            identity,
            streams: save_micro_values(streams, 10240)?,
        })
    }
    pub(in crate::qwen_forward) fn prepare_micro_initial(
        binding: &ModelBinding,
        layer: LayerId,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        if layer.get() != 0 {
            return Err(Error::IdentityMismatch);
        }
        let input = txn.input()?;
        txn.validate_input(input.token(), input.position())?;
        txn.validate_binding(input.binding_identity())?;
        // Copy before ending the immutable real InputReady borrow.
        let streams = save_micro_values(input.streams().values(), 10240)?;
        let identity = TokenLayer::new(input.token(), input.position(), layer);
        validate_layer(layer, binding.layer_count())?;
        identity.validate(txn.token(), txn.position(), layer)?;
        Ok(GrMicroInput { binding: binding.identity(), role: GrRole::Attention(layer.get()), identity, streams })
    }
    pub(in crate::qwen_forward) fn prepare_micro_after_ple(
        binding: &ModelBinding,
        layer: LayerId,
        ple: &PleReady,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        if layer.get() != 1 {
            return Err(Error::IdentityMismatch);
        }
        ple.validate_origin(&binding.identity())?;
        ple.identity().validate(txn.token(), txn.position(), layer)?;
        Self::mint_micro_input(binding, layer, ple.streams(), ple.identity(), txn)
    }
    pub(in crate::qwen_forward) fn prepare_micro_after_ffn(
        binding: &ModelBinding,
        layer: LayerId,
        previous: &InjectedResidual,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroInput> {
        txn.validate_binding(&binding.identity())?;
        validate_layer(layer, binding.layer_count())?;
        if layer.get() == 1 {
            return Err(Error::IdentityMismatch);
        }
        let prior = layer.get().checked_sub(1).ok_or(Error::IdentityMismatch)?;
        let previous_layer = LayerId::new(u64::from(prior), Dimension::new(u64::from(binding.layer_count()))?)?;
        previous.validate_origin(&binding.identity(), GrRole::Ffn(prior))?;
        previous.identity.validate(txn.token(), txn.position(), previous_layer)?;
        Self::mint_micro_input(
            binding,
            layer,
            previous.streams(),
            TokenLayer::new(txn.token(), txn.position(), layer),
            txn,
        )
    }
    pub(in crate::qwen_forward) fn read_micro_attention<'ctx>(
        binding: &ModelBinding,
        context: &Context<'_>,
        inputs: Vec<GrMicroInput>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<GrMicroAttention<'ctx>> {
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        if !(1..=64).contains(&inputs.len()) {
            return Err(Error::InvalidDimension);
        }
        let batch = collect_micro_batch(binding, &inputs)?;
        let (resident, weights) = micro_weights(cache, binding, batch.role)?;
        let mut device = GrMicroDevice::Legacy(Box::new(
            context.gr_microbatch_read(inputs.len(), &batch.streams).map_err(micro_driver_error)?,
        ));
        let env = GrBatchScope { binding, cache, context };
        let result = (|| {
            let weights = ready_micro_weights(weights)?;
            let values = device.read(weights, resident.weights.epsilon()).map_err(micro_driver_error)?;
            env.detach_rows(inputs, &values, &failed)
        })();
        env.seal(batch, device, failed, result)
    }
    pub(in crate::qwen_forward) fn read_micro_attention_native<'ctx>(
        binding: &ModelBinding,
        context: &Context<'_>,
        inputs: Vec<GrMicroInput>,
        cache: &DenseWeightCache<'ctx>,
    ) -> Result<GrMicroAttention<'ctx>> {
        let context = cache.retained_context(binding, context)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        check_native_capacity(binding, cache, context, inputs.len())?;
        let batch = collect_micro_batch(binding, &inputs)?;
        let (resident, weights) = micro_weights(cache, binding, batch.role)?;
        let mut device = open_native_micro_device(binding, cache, context, inputs.len(), &batch.streams)?;
        let env = GrBatchScope { binding, cache, context };
        let result = (|| {
            let weights = ready_micro_weights(weights)?;
            let values = device.read_native(env, weights, resident.weights.epsilon())?;
            env.detach_rows(inputs, &values, &failed)
        })();
        env.seal(batch, device, failed, result)
    }
    pub(in crate::qwen_forward) fn prepare_micro_attention_block(
        binding: &ModelBinding,
        bank: &GrMicroAttentionBank<'_>,
        request: MicroBlockRequest<'_>,
        txn: &mut QwenStepTxn,
    ) -> Result<GrMicroAttentionBlock> {
        let MicroBlockRequest { index, read, block, identity } = request;
        read.retained_handoff_available()?;
        txn.validate_binding(&binding.identity())?;
        check_micro_bank(bank, binding, txn)?;
        let expected = *bank.rows.get(index).ok_or(Error::IdentityMismatch)?;
        check_micro_read(read, bank, (expected, identity), txn)?;
        let block = save_micro_values(block, 2560)?;
        // Original single-use detached row remains the source of publication.
        read.claim_retained_handoff(&bank.failed)?;
        Ok(GrMicroAttentionBlock { owner: Rc::clone(&bank.owner), identity, block })
    }
}

// The bank belongs to this binding, has not failed and was opened on the transaction's context.
fn check_micro_bank(bank: &GrMicroAttentionBank<'_>, binding: &ModelBinding, txn: &QwenStepTxn) -> Result<()> {
    if !bank.binding.matches(&binding.identity())
        || bank.failed.get()
        || !std::ptr::eq(bank.context, txn.cuda_context()?)
    {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
// The detached read is the bank's own row: origin, transport, transaction position and expected identity.
fn check_micro_read(
    read: &DetachedGrRead,
    bank: &GrMicroAttentionBank<'_>,
    (expected, identity): (TokenLayer, TokenLayer),
    txn: &QwenStepTxn,
) -> Result<()> {
    read.ready().validate_origin(&bank.binding, bank.role)?;
    read.validate_retained_transport(&bank.failed)?;
    expected.validate(txn.token(), txn.position(), expected.layer())?;
    if identity != expected || read.ready().identity() != expected {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
// The native batch holds at least one row and no more than the prompt capacity.
fn check_native_capacity(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'_>,
    context: &Context<'_>,
    rows: usize,
) -> Result<()> {
    if rows == 0 || rows > cache.native_prompt_capacity(binding, context)? {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}
// The four weight matrices, each of which must have resolved.
fn ready_micro_weights<'c, 'ctx>(weights: MicroWeights<'c, 'ctx>) -> Result<[&'c DeviceBuffer<'ctx>; 4]> {
    let [gamma, down, up, inject] = weights;
    Ok([gamma?, down?, up?, inject?])
}

// The role, saved streams and row identities of one micro batch; every row must be the next position of one layer.
struct MicroBatch {
    role: GrRole,
    streams: Vec<f32>,
    identities: Vec<TokenLayer>,
}
fn collect_micro_batch(binding: &ModelBinding, inputs: &[GrMicroInput]) -> Result<MicroBatch> {
    let role = inputs[0].role;
    let layer = inputs[0].identity.layer();
    let first = inputs[0].identity.position().get();
    if role != GrRole::Attention(layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    let mut streams = Vec::new();
    streams.try_reserve_exact(inputs.len() * 10240).map_err(|_| Error::InputAllocation)?;
    let mut identities = Vec::new();
    identities.try_reserve_exact(inputs.len()).map_err(|_| Error::InputAllocation)?;
    for (index, input) in inputs.iter().enumerate() {
        input.validate_origin(&binding.identity(), role)?;
        if input.identity.layer() != layer
            || input.identity.position().get() != first.checked_add(index as u64).ok_or(Error::Overflow)?
        {
            return Err(Error::IdentityMismatch);
        }
        streams.extend_from_slice(&input.streams);
        identities.push(input.identity);
    }
    Ok(MicroBatch { role, streams, identities })
}
type MicroWeights<'c, 'ctx> = [Result<&'c DeviceBuffer<'ctx>>; 4];
fn micro_weights<'c, 'ctx>(
    cache: &'c DenseWeightCache<'ctx>,
    binding: &ModelBinding,
    role: GrRole,
) -> Result<(&'c GrResident, MicroWeights<'c, 'ctx>)> {
    let resident = cache.gr(binding, role)?;
    if !resident.weights.matches(&binding.identity(), role) {
        return Err(Error::IdentityMismatch);
    }
    let weights = cache.gr_buffers(resident)?.map(|w| w.ok_or(Error::IdentityMismatch));
    Ok((resident, weights))
}
fn open_native_micro_device<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    rows: usize,
    streams: &[f32],
) -> Result<GrMicroDevice<'ctx>> {
    // Actual owned baseline config39b9 selects Original HighOnly.
    // Hi+low must use a separately identity-bound factory, not env inference.
    Ok(GrMicroDevice::Native(Box::new(
        if cache.native_prompt_capacity(binding, context)? == 64 {
            context.gr_native_batch(rows, streams, leleka_cuda_driver::GrNativeProfile::HighOnly)
        } else {
            context.gr_native_prompt_batch(rows, streams, leleka_cuda_driver::GrNativeProfile::HighOnly)
        }
        .map_err(micro_driver_error)?,
    )))
}
impl<'a, 'ctx> GrBatchScope<'a, 'ctx> {
    fn detach_rows(
        &self,
        inputs: Vec<GrMicroInput>,
        values: &leleka_cuda_driver::GrMicroValues,
        failed: &Rc<Cell<bool>>,
    ) -> Result<Vec<DetachedGrRead>> {
        validate_values(&values.mixed, inputs.len() * 2560)?;
        validate_values(&values.inject, inputs.len() * 4)?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(inputs.len()).map_err(|_| Error::InputAllocation)?;
        for (index, input) in inputs.into_iter().enumerate() {
            rows.push(DetachedGrRead::from_micro_ready(
                ResidualReady {
                    binding: input.binding,
                    identity: input.identity,
                    role: input.role,
                    streams: input.streams,
                    mixed: save_micro_values(&values.mixed[index * 2560..(index + 1) * 2560], 2560)?,
                    inject: values.inject[index * 4..(index + 1) * 4]
                        .try_into()
                        .map_err(|_| Error::InvalidDimension)?,
                },
                Rc::clone(failed),
            ));
        }
        self.cache.retained_context(self.binding, self.context)?;
        Ok(rows)
    }
    fn refuse_device(device: GrMicroDevice<'ctx>, failed: &Cell<bool>, primary: Error) -> Error {
        if device.is_failed() {
            failed.set(true);
        }
        let cleanup = device.close().map_err(micro_driver_error);
        if cleanup.is_err() {
            failed.set(true);
        }
        primary
    }
    // On refusal the device owner is closed (latching its failure); on success it joins the bank.
    fn seal(
        &self,
        batch: MicroBatch,
        device: GrMicroDevice<'ctx>,
        failed: Rc<Cell<bool>>,
        result: Result<Vec<DetachedGrRead>>,
    ) -> Result<GrMicroAttention<'ctx>> {
        let rows = match result {
            Ok(rows) => rows,
            Err(primary) => return Err(Self::refuse_device(device, &failed, primary)),
        };
        Ok(GrMicroAttention {
            rows,
            bank: GrMicroAttentionBank {
                binding: self.binding.identity(),
                role: batch.role,
                rows: batch.identities,
                owner: Rc::new(()),
                context: self.context,
                failed,
                device: Some(device),
            },
        })
    }
}
