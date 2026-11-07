//! Native target/verification QSA consumes actual INT8 append and clock decode.
//! It never substitutes the prompt MMA/exp2/HALF Out program or old FP16 cache.
use super::{
    contract::{Error, LayerId, Result, Stage, TokenLayer},
    dense_weight_cache::DenseWeightCache,
    gr::ResidualReady,
    qsa_decode_index::QsaDecodeIndex,
    qsa_index::{
        QsaPending, QsaPrior, allocate, download, driver_error, project_scratch_out_numeric, upload, validate_values,
    },
    session::QwenStepTxn,
};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, ModelBinding, QsaMatrixKind, QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{
    CompletedQsaKvAppend, Context, DeviceBuffer, NativeBatchWorkspace, QsaAttentionInputs, QsaKvInputs,
    QsaNativeDecode, QsaNativeGate, QsaPromptKv, QsaPromptStage,
};
use std::{cell::Cell, rc::Rc};

fn driver(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}

/// Only `complete` below mints this actual finished current transaction product.
/// The final caller still stages its authentic pending state in the existing journal.
pub(super) struct NativeDecodeAttentionRow<'source, 'ctx> {
    binding: BindingIdentity,
    identity: TokenLayer,
    context: &'ctx Context<'ctx>,
    provider: Rc<QsaWeights>,
    transaction: Rc<()>,
    source: &'source ResidualReady,
    prior: QsaPrior,
    pending: QsaPending,
    values: Box<[f32]>,
}
impl NativeDecodeAttentionRow<'_, '_> {
    pub(super) fn into_parts(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<(TokenLayer, Box<[f32]>, QsaPending)> {
        let env = Env { binding, cache, txn };
        self.check_step(env, layer, input)?;
        self.check_owners(env, layer, input)?;
        self.pending.validate(&self.prior, self.identity)?;
        validate_values(&self.values, 2560)?;
        Ok((self.identity, self.values, self.pending))
    }
    /// The input row, the step and the prior are the ones this row was attended at.
    fn check_step(&self, env: Env<'_, '_, '_, '_>, layer: LayerId, input: &ResidualReady) -> Result<()> {
        let Env { binding, txn, .. } = env;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        self.identity.validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(&self.prior, layer)
    }
    /// The context, the source row, the weights and the transaction owner are the row's own.
    fn check_owners(&self, env: Env<'_, '_, '_, '_>, layer: LayerId, input: &ResidualReady) -> Result<()> {
        let Env { binding, cache, txn } = env;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !std::ptr::eq(input, self.source)
            || !Rc::ptr_eq(&self.provider, &entry.weights)
            || !Rc::ptr_eq(&self.transaction, &txn.residual_handoff_owner()?)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

/// The genuine current transaction with the model's binding and weight cache.
#[derive(Clone, Copy)]
struct Env<'a, 't, 'd, 'ctx> {
    binding: &'a ModelBinding,
    cache: &'a DenseWeightCache<'ctx>,
    txn: &'a QwenStepTxn<'t, 'd>,
}

/// The separate admitted exclusive owners of one native decode step.
pub(super) struct NativeDecodeDevices<'a, 'ctx> {
    attention: &'a mut QsaNativeDecode<'ctx>,
    kv: &'a mut QsaPromptKv<'ctx>,
    stage: &'a mut QsaPromptStage<'ctx>,
    gate_owner: &'a mut QsaNativeGate<'ctx>,
    workspace: &'a mut NativeBatchWorkspace<'ctx>,
}
impl<'a, 'ctx> NativeDecodeDevices<'a, 'ctx> {
    /// The layer's owners out of the resources' optional slots (the first missing one refuses).
    pub(super) fn bind(
        attention: &'a mut Option<QsaNativeDecode<'ctx>>,
        kv: &'a mut QsaPromptKv<'ctx>,
        stage: &'a mut Option<QsaPromptStage<'ctx>>,
        gate_owner: &'a mut Option<QsaNativeGate<'ctx>>,
        workspace: &'a mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Self> {
        let attention = attention.as_mut().ok_or(Error::IdentityMismatch)?;
        let stage = stage.as_mut().ok_or(Error::IdentityMismatch)?;
        let gate_owner = gate_owner.as_mut().ok_or(Error::IdentityMismatch)?;
        Ok(Self { attention, kv, stage, gate_owner, workspace })
    }
}

#[allow(clippy::too_many_arguments)] // Genuine current txn plus separate admitted exclusive owners.
pub(super) fn complete<'source, 'lease, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    txn: &QwenStepTxn<'_, '_>,
    layer: LayerId,
    input: &'source ResidualReady,
    prior: &QsaPrior,
    index: QsaDecodeIndex<'source, 'lease, 'ctx>,
    mut devices: NativeDecodeDevices<'_, 'ctx>,
) -> Result<NativeDecodeAttentionRow<'source, 'ctx>> {
    let operation = complete_row(Env { binding, cache, txn }, layer, input, prior, &index, &mut devices);
    // Always close the real index product, including later gate/Out refusal.
    let cleanup = index.close();
    match operation {
        Err(primary) => Err(primary),
        Ok(row) => {
            cleanup?;
            Ok(row)
        }
    }
}

fn complete_row<'source, 'ctx>(
    env: Env<'_, '_, '_, 'ctx>,
    layer: LayerId,
    input: &'source ResidualReady,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'source, '_, 'ctx>,
    devices: &mut NativeDecodeDevices<'_, 'ctx>,
) -> Result<NativeDecodeAttentionRow<'source, 'ctx>> {
    let (context, transaction, provider) = admit_row(env, layer, input, prior, index)?;
    let (append, attended) = append_attend(env, prior, index, devices)?;
    let values = gate_out(env, context, &provider, &attended, index, devices)?;
    recheck(env, layer, input, prior, (index, &transaction))?;
    let prefix = index.prefix_for_txn(env.binding, env.cache, env.txn)?;
    let next = append.snapshot_after(0).map_err(driver)?;
    let pending = QsaPending::from_prompt_completion(prior, input.identity(), next, prefix, devices.kv)?;
    pending.validate(prior, input.identity())?;
    validate_values(&values, 2560)?;
    let binding = env.binding.identity();
    let (identity, source, prior) = (input.identity(), input, prior.clone());
    Ok(NativeDecodeAttentionRow { binding, identity, context, provider, transaction, source, prior, pending, values })
}

/// The index, the prior and the residual belong to the current step: (context, transaction owner, layer weights).
fn admit_row<'ctx>(
    env: Env<'_, '_, '_, 'ctx>,
    layer: LayerId,
    input: &ResidualReady,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'_, '_, 'ctx>,
) -> Result<(&'ctx Context<'ctx>, Rc<()>, Rc<QsaWeights>)> {
    let Env { binding, cache, txn } = env;
    check_row_inputs(env, layer, input, prior, index)?;
    let context = cache.retained_context(binding, txn.cuda_context()?)?;
    super::qsa_index::admit_budget(context)?;
    let transaction = txn.residual_handoff_owner()?;
    let entry = cache.qsa(binding, layer.get())?;
    if !entry.weights.matches(&binding.identity(), layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok((context, transaction, entry.weights.clone()))
}

fn check_row_inputs(
    env: Env<'_, '_, '_, '_>,
    layer: LayerId,
    input: &ResidualReady,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'_, '_, '_>,
) -> Result<()> {
    let Env { binding, cache, txn } = env;
    index.validate(binding, cache, txn, layer, input)?;
    txn.validate_qsa_prior(prior, layer)?;
    input.identity().validate(txn.token(), txn.position(), layer)?;
    input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    if !std::ptr::eq(index.source(), input) || index.identity() != input.identity() {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

/// The step's K/V appended to the owner-bound canonical INT8 prior, and attended over the selected blocks.
fn append_attend(
    env: Env<'_, '_, '_, '_>,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'_, '_, '_>,
    devices: &mut NativeDecodeDevices<'_, '_>,
) -> Result<(CompletedQsaKvAppend, Box<[f32]>)> {
    let append = append_kv(env, prior, index, devices)?;
    let attended = attend_selected(env, index, devices, &append)?;
    Ok((append, attended))
}

/// The step's K/V appended to the owner-bound canonical INT8 prior.
fn append_kv(
    env: Env<'_, '_, '_, '_>,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'_, '_, '_>,
    devices: &mut NativeDecodeDevices<'_, '_>,
) -> Result<CompletedQsaKvAppend> {
    let Env { binding, cache, txn } = env;
    let NativeDecodeDevices { kv, stage, workspace, .. } = devices;
    // Owner-bound canonical INT8 prior; no arbitrary end or halfword conversion.
    let snapshot = prior.native_snapshot(kv)?;
    let append = index.with_completed_kv(binding, cache, txn, |k, v| {
        let inputs = QsaKvInputs::new(k, v, 1).map_err(driver)?;
        kv.append(workspace, stage, snapshot, &inputs).map_err(driver)
    })?;
    if append.rows() != 1 {
        return Err(Error::IdentityMismatch);
    }
    Ok(append)
}

/// The appended K/V attended over the selected blocks; the attended values and the gate are finite.
fn attend_selected(
    env: Env<'_, '_, '_, '_>,
    index: &QsaDecodeIndex<'_, '_, '_>,
    devices: &mut NativeDecodeDevices<'_, '_>,
    append: &CompletedQsaKvAppend,
) -> Result<Box<[f32]>> {
    let Env { binding, cache, txn } = env;
    let NativeDecodeDevices { attention, kv, workspace, .. } = devices;
    let attended = index.with_completed_buffers(binding, cache, txn, |q, ids, steps| {
        let inputs = QsaAttentionInputs::new(q, ids, steps, 1).map_err(driver)?;
        let actual = attention.attend(workspace, kv, append.final_snapshot(), &inputs).map_err(driver)?;
        if actual.rows() != 1 {
            return Err(Error::IdentityMismatch);
        }
        actual.into_values().map_err(driver)
    })?;
    validate_values(&attended, 6144)?;
    validate_values(index.gate(), 6144)?;
    Ok(attended)
}

/// Native decode gate F32 expf/multiply; Out is the original scalar Q8_1
/// projection. Prompt gate HALF/GEMM and DOUBLE fallback are not selected.
fn gate_out<'ctx>(
    env: Env<'_, '_, '_, 'ctx>,
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
    attended: &[f32],
    index: &QsaDecodeIndex<'_, '_, 'ctx>,
    devices: &mut NativeDecodeDevices<'_, 'ctx>,
) -> Result<Box<[f32]>> {
    let failed = env.cache.transport_failure_flag(env.binding, context)?;
    let owners = (&mut *devices.gate_owner, &mut *devices.workspace);
    gate_and_out(env, context, weights, (attended, index.gate()), owners, &failed)
}

/// The index, the prior and the transaction owner are still the step's own after the launches.
fn recheck(
    env: Env<'_, '_, '_, '_>,
    layer: LayerId,
    input: &ResidualReady,
    prior: &QsaPrior,
    (index, transaction): (&QsaDecodeIndex<'_, '_, '_>, &Rc<()>),
) -> Result<()> {
    let Env { binding, cache, txn } = env;
    index.validate(binding, cache, txn, layer, input)?;
    txn.validate_qsa_prior(prior, layer)?;
    if !Rc::ptr_eq(transaction, &txn.residual_handoff_owner()?) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

fn gate_and_out<'ctx>(
    env: Env<'_, '_, '_, 'ctx>,
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
    (attended, gate): (&[f32], &[f32]),
    owners: (&mut QsaNativeGate<'ctx>, &mut NativeBatchWorkspace<'ctx>),
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    let mut buffers: [Option<DeviceBuffer<'ctx>>; 4] = std::array::from_fn(|_| None);
    let operation = (|| {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(attended, 6144)?;
        validate_values(gate, 6144)?;
        apply_gate(context, (attended, gate), owners, &mut buffers)?;
        project_gated(env, context, weights, &mut buffers)
    })();
    let cleanup = release_all(buffers);
    if matches!(&operation, Err(Error::CudaExecution)) || cleanup.is_err() || context.is_poisoned() {
        failed.set(true);
    }
    match operation {
        Err(primary) => Err(primary),
        Ok(values) => {
            cleanup?;
            Ok(values)
        }
    }
}

/// Every buffer is released; the first failure is returned.
fn release_all(buffers: [Option<DeviceBuffer<'_>>; 4]) -> Result<()> {
    let mut cleanup = Ok(());
    for buffer in buffers.into_iter().flatten() {
        if let Err(error) = buffer.release().map_err(driver) {
            if cleanup.is_ok() {
                cleanup = Err(error);
            }
        }
    }
    cleanup
}

/// Uploads the attended tensor and the gate and runs the native gate into `buffers[2]`.
fn apply_gate<'ctx>(
    context: &'ctx Context<'ctx>,
    (attended, gate): (&[f32], &[f32]),
    (owner, workspace): (&mut QsaNativeGate<'ctx>, &mut NativeBatchWorkspace<'ctx>),
    buffers: &mut [Option<DeviceBuffer<'ctx>>; 4],
) -> Result<()> {
    buffers[0] = Some(upload(context, attended)?);
    buffers[1] = Some(upload(context, gate)?);
    buffers[2] = Some(allocate(context, 6144)?);
    let (inputs, outputs) = buffers.split_at_mut(2);
    owner
        .apply(
            workspace,
            inputs[0].as_ref().ok_or(Error::IdentityMismatch)?,
            inputs[1].as_ref().ok_or(Error::IdentityMismatch)?,
            outputs[0].as_mut().ok_or(Error::IdentityMismatch)?,
        )
        .map_err(driver)
}

/// Entire attended tensor was finite before gate, and entire gated result
/// is finite BEFORE acquiring Out, so a later projection cannot mask it.
fn project_gated<'ctx>(
    env: Env<'_, '_, '_, 'ctx>,
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
    buffers: &mut [Option<DeviceBuffer<'ctx>>; 4],
) -> Result<Box<[f32]>> {
    let gated = download(buffers[2].as_ref().ok_or(Error::IdentityMismatch)?, 6144)?;
    validate_values(&gated, 6144)?;
    let (matrix, kind) = out_matrix(env, weights)?;
    buffers[3] = Some(allocate(context, 2560)?);
    let (inputs, outputs) = buffers.split_at_mut(3);
    project_scratch_out_numeric(
        context,
        matrix,
        inputs[2].as_ref().ok_or(Error::IdentityMismatch)?,
        outputs[0].as_mut().ok_or(Error::IdentityMismatch)?,
        kind,
    )
}

/// The layer's Out matrix; this selected literal native profile only has Original quantized kinds, and BF16 must not
/// silently become a different decode arithmetic fallback.
fn out_matrix<'c, 'ctx>(
    env: Env<'c, '_, '_, 'ctx>,
    weights: &QsaWeights,
) -> Result<(&'c DeviceBuffer<'ctx>, QsaMatrixKind)> {
    let entry = env.cache.qsa(env.binding, weights.layer())?;
    if !std::ptr::eq(entry.weights.as_ref(), weights) || weights.shape(QsaMatrixRole::Out) != (6144, 2560) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = env.cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    if kind == QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    Ok((matrix, kind))
}
