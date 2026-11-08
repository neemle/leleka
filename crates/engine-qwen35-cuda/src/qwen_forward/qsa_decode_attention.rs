//! Native target/verification QSA consumes actual INT8 append and clock decode.
//! It never substitutes the prompt MMA/exp2/HALF Out program or old FP16 cache.
use super::{
    contract::{Error, LayerId, Result, Stage, TokenLayer},
    gr::ResidualReady,
    qsa_decode_index::{DecodeStepOwners, QsaDecodeIndex},
    qsa_index::{
        QsaPending, QsaPrior, allocate, download, driver_error, project_scratch_out_numeric, upload, validate_values,
    },
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole, QsaMatrixKind, QsaMatrixRole, QsaWeights};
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
        owners: DecodeStepOwners<'_, '_, '_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<(TokenLayer, Box<[f32]>, QsaPending)> {
        self.check_step(owners, layer, input)?;
        self.check_owners(owners, layer, input)?;
        self.pending.validate(&self.prior, self.identity)?;
        validate_values(&self.values, 2560)?;
        Ok((self.identity, self.values, self.pending))
    }
    /// The input row, the step and the prior are the ones this row was attended at.
    fn check_step(
        &self,
        owners: DecodeStepOwners<'_, '_, '_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<()> {
        let DecodeStepOwners { binding, txn, .. } = owners;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        self.identity.validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(&self.prior, layer)
    }
    /// The context, the source row, the weights and the transaction owner are the row's own.
    fn check_owners(
        &self,
        owners: DecodeStepOwners<'_, '_, '_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<()> {
        let DecodeStepOwners { binding, cache, txn } = owners;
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

/// The attention step one native decode completes: its layer, the certified residual input and the prior state it
/// extends.
#[derive(Clone, Copy)]
pub(super) struct DecodeStep<'source, 'prior> {
    pub(super) layer: LayerId,
    pub(super) input: &'source ResidualReady,
    pub(super) prior: &'prior QsaPrior,
}

/// What admission binds to a row before the launches: its context, the transaction owner and the layer weights.
struct AdmittedRow<'ctx> {
    context: &'ctx Context<'ctx>,
    transaction: Rc<()>,
    provider: Rc<QsaWeights>,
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

/// Complete one native decode row: the genuine current transaction plus the separate admitted exclusive owners.
pub(super) fn complete<'source, 'lease, 'ctx>(
    owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
    step: DecodeStep<'source, '_>,
    index: QsaDecodeIndex<'source, 'lease, 'ctx>,
    mut devices: NativeDecodeDevices<'_, 'ctx>,
) -> Result<NativeDecodeAttentionRow<'source, 'ctx>> {
    let operation = complete_row(owners, step, &index, &mut devices);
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
    owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
    step: DecodeStep<'source, '_>,
    index: &QsaDecodeIndex<'source, '_, 'ctx>,
    devices: &mut NativeDecodeDevices<'_, 'ctx>,
) -> Result<NativeDecodeAttentionRow<'source, 'ctx>> {
    let DecodeStep { input, prior, .. } = step;
    let admitted = admit_row(owners, step, index)?;
    let (append, attended) = append_attend(owners, prior, index, devices)?;
    let values = gate_out(owners, &admitted, &attended, index, devices)?;
    recheck(owners, step, index, &admitted.transaction)?;
    let prefix = index.prefix_for_txn(owners.binding, owners.cache, owners.txn)?;
    let next = append.snapshot_after(0).map_err(driver)?;
    let pending = QsaPending::from_prompt_completion(prior, input.identity(), next, prefix, devices.kv)?;
    pending.validate(prior, input.identity())?;
    validate_values(&values, 2560)?;
    let binding = owners.binding.identity();
    let (identity, source, prior) = (input.identity(), input, prior.clone());
    let AdmittedRow { context, transaction, provider } = admitted;
    Ok(NativeDecodeAttentionRow { binding, identity, context, provider, transaction, source, prior, pending, values })
}

/// The index, the prior and the residual belong to the current step: the row's context, transaction owner and weights.
fn admit_row<'ctx>(
    owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
    step: DecodeStep<'_, '_>,
    index: &QsaDecodeIndex<'_, '_, 'ctx>,
) -> Result<AdmittedRow<'ctx>> {
    let DecodeStepOwners { binding, cache, txn } = owners;
    check_row_inputs(owners, step, index)?;
    let context = cache.retained_context(binding, txn.cuda_context()?)?;
    super::qsa_index::admit_budget(context)?;
    let transaction = txn.residual_handoff_owner()?;
    let entry = cache.qsa(binding, step.layer.get())?;
    if !entry.weights.matches(&binding.identity(), step.layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(AdmittedRow { context, transaction, provider: entry.weights.clone() })
}

fn check_row_inputs(
    owners: DecodeStepOwners<'_, '_, '_, '_>,
    step: DecodeStep<'_, '_>,
    index: &QsaDecodeIndex<'_, '_, '_>,
) -> Result<()> {
    let DecodeStepOwners { binding, cache, txn } = owners;
    let DecodeStep { layer, input, prior } = step;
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
    owners: DecodeStepOwners<'_, '_, '_, '_>,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'_, '_, '_>,
    devices: &mut NativeDecodeDevices<'_, '_>,
) -> Result<(CompletedQsaKvAppend, Box<[f32]>)> {
    let append = append_kv(owners, prior, index, devices)?;
    let attended = attend_selected(owners, index, devices, &append)?;
    Ok((append, attended))
}

/// The step's K/V appended to the owner-bound canonical INT8 prior.
fn append_kv(
    owners: DecodeStepOwners<'_, '_, '_, '_>,
    prior: &QsaPrior,
    index: &QsaDecodeIndex<'_, '_, '_>,
    devices: &mut NativeDecodeDevices<'_, '_>,
) -> Result<CompletedQsaKvAppend> {
    let DecodeStepOwners { binding, cache, txn } = owners;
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
    owners: DecodeStepOwners<'_, '_, '_, '_>,
    index: &QsaDecodeIndex<'_, '_, '_>,
    devices: &mut NativeDecodeDevices<'_, '_>,
    append: &CompletedQsaKvAppend,
) -> Result<Box<[f32]>> {
    let DecodeStepOwners { binding, cache, txn } = owners;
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
    owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
    admitted: &AdmittedRow<'ctx>,
    attended: &[f32],
    index: &QsaDecodeIndex<'_, '_, 'ctx>,
    devices: &mut NativeDecodeDevices<'_, 'ctx>,
) -> Result<Box<[f32]>> {
    let failed = owners.cache.transport_failure_flag(owners.binding, admitted.context)?;
    let gate_devices = (&mut *devices.gate_owner, &mut *devices.workspace);
    gate_and_out(owners, admitted, (attended, index.gate()), gate_devices, &failed)
}

/// The index, the prior and the transaction owner are still the step's own after the launches.
fn recheck(
    owners: DecodeStepOwners<'_, '_, '_, '_>,
    step: DecodeStep<'_, '_>,
    index: &QsaDecodeIndex<'_, '_, '_>,
    transaction: &Rc<()>,
) -> Result<()> {
    let DecodeStepOwners { binding, cache, txn } = owners;
    let DecodeStep { layer, input, prior } = step;
    index.validate(binding, cache, txn, layer, input)?;
    txn.validate_qsa_prior(prior, layer)?;
    if !Rc::ptr_eq(transaction, &txn.residual_handoff_owner()?) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

fn gate_and_out<'ctx>(
    owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
    admitted: &AdmittedRow<'ctx>,
    (attended, gate): (&[f32], &[f32]),
    gate_devices: (&mut QsaNativeGate<'ctx>, &mut NativeBatchWorkspace<'ctx>),
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    let context = admitted.context;
    let mut buffers: [Option<DeviceBuffer<'ctx>>; 4] = std::array::from_fn(|_| None);
    let operation = (|| {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(attended, 6144)?;
        validate_values(gate, 6144)?;
        apply_gate(context, (attended, gate), gate_devices, &mut buffers)?;
        project_gated(owners, context, &admitted.provider, &mut buffers)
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
    owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
    buffers: &mut [Option<DeviceBuffer<'ctx>>; 4],
) -> Result<Box<[f32]>> {
    let gated = download(buffers[2].as_ref().ok_or(Error::IdentityMismatch)?, 6144)?;
    validate_values(&gated, 6144)?;
    let (matrix, kind) = out_matrix(owners, weights)?;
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
    owners: DecodeStepOwners<'c, 'ctx, '_, '_>,
    weights: &QsaWeights,
) -> Result<(&'c DeviceBuffer<'ctx>, QsaMatrixKind)> {
    let entry = owners.cache.qsa(owners.binding, weights.layer())?;
    if !std::ptr::eq(entry.weights.as_ref(), weights) || weights.shape(QsaMatrixRole::Out) != (6144, 2560) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = owners.cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    if kind == QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
    Ok((matrix, kind))
}
