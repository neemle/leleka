//! Genuine current scalar target/MTP continuation of the same live resident
//! layer. Old scalar projection/gate/Out math is retained; no index/page image.
use super::impl_residentqsalayer::mint;
use super::*;
use leleka_cuda_driver::{
    OriginalQsaResidentScalarIndex, OriginalQsaResidentScalarSelection, QsaAttentionInputs, QsaNativeDecode,
    QsaNativeGate,
};
use std::cell::Cell;
fn driver(e: leleka_cuda_driver::Error) -> Error {
    device_error(e)
}
pub(in crate::qwen_forward) struct ResidentQsaScalar<'source, 'lease, 'index, 'weights, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    prior: ResidentQsaPrior<'ctx>,
    provider: Rc<QsaWeights>,
    transaction: Rc<()>,
    gate: Box<[f32]>,
    selected: OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>,
    kv: &'index mut OriginalQsaMappedJournal<'ctx>,
}
pub(in crate::qwen_forward) struct ResidentQsaScalarReady<'source, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    provider: Rc<QsaWeights>,
    transaction: Rc<()>,
    values: Box<[f32]>,
    seal: ResidentQsaSeal<'ctx>,
}
/// The attention, transport and gate owners of one scalar row.
type ScalarOwners<'a, 'ctx> =
    (&'a mut QsaNativeDecode<'ctx>, &'a mut OriginalQsaResidentTransport<'ctx>, &'a mut QsaNativeGate<'ctx>);
/// The five host projections of one input row and the head-gate slice of the full Q.
struct ScalarHost {
    raw: Box<[f32]>,
    k: Box<[f32]>,
    v: Box<[f32]>,
    qfull: Box<[f32]>,
    iq: Box<[f32]>,
    gate: Box<[f32]>,
}
impl ScalarHost {
    fn gather(
        context: &Context<'_>,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        entry: &QsaResident,
        input: &ResidualReady,
    ) -> Result<Self> {
        let at = |role| project(context, binding, &entry.weights, role, input.mixed(), Some(cache));
        let raw = at(QsaMatrixRole::IndexK)?;
        let k = at(QsaMatrixRole::K)?;
        let v = at(QsaMatrixRole::V)?;
        let qfull = at(QsaMatrixRole::Q)?;
        let iq = at(QsaMatrixRole::IndexQ)?;
        for (values, n) in [(&raw, 128), (&k, 512), (&v, 512), (&qfull, 12288), (&iq, 512)] {
            validate_values(values, n)?;
        }
        let gate = scalar_gate(&qfull)?;
        Ok(Self { raw, k, v, qfull, iq, gate })
    }
    fn select<'lease, 'index, 'weights, 'ctx>(
        &self,
        owner: &'lease mut OriginalQsaResidentScalarIndex<'ctx>,
        (resident, prior): (&'index mut OriginalQsaResidentIndex<'ctx>, &OriginalQsaIndexCheckpoint<'ctx>),
        norms: [&'weights DeviceBuffer<'ctx>; 4],
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>> {
        owner
            .prepare(resident, prior, &self.raw, &self.k, &self.v, &self.qfull, &self.iq, norms, workspace)
            .map_err(driver)
    }
}
fn scalar_gate(qfull: &[f32]) -> Result<Box<[f32]>> {
    let mut gate = Vec::new();
    gate.try_reserve_exact(6144).map_err(|_| Error::InputAllocation)?;
    for head in 0..24 {
        gate.extend_from_slice(&qfull[head * 512 + 256..head * 512 + 512]);
    }
    validate_values(&gate, 6144)?;
    Ok(gate.into_boxed_slice())
}
fn check_txn_input(txn: &QwenStepTxn<'_, '_>, binding: &ModelBinding, input: &ResidualReady) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    txn.validate_input(input.identity().token(), input.identity().position())
}
fn check_scalar_txn(
    txn: &QwenStepTxn<'_, '_>,
    binding: &ModelBinding,
    input: &ResidualReady,
    layer: LayerId,
    prior: &ResidentQsaPrior<'_>,
) -> Result<()> {
    check_txn_input(txn, binding, input)?;
    input.identity().validate(txn.token(), txn.position(), layer)?;
    input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    txn.validate_projection_branch(&prior.0.origin)
}
fn check_scalar_shapes(entry: &QsaResident) -> Result<()> {
    for (role, width) in [
        (QsaMatrixRole::IndexK, 128),
        (QsaMatrixRole::K, 512),
        (QsaMatrixRole::V, 512),
        (QsaMatrixRole::Q, 12288),
        (QsaMatrixRole::IndexQ, 512),
    ] {
        if entry.weights.shape(role) != (2560, width) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}
impl<'ctx> ResidentQsaLayer<'ctx> {
    /// The guards of `prepare_scalar` before any projection: the step, the lineage, the weights and the input.
    fn scalar_guards<'w>(
        &self,
        binding: &ModelBinding,
        cache: &'w DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        prior: &ResidentQsaPrior<'ctx>,
    ) -> Result<(&'ctx Context<'ctx>, &'w QsaResident, Rc<()>)> {
        check_scalar_txn(txn, binding, input, layer, prior)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        cache.validate(binding)?;
        let entry = cache.qsa(binding, layer.get())?;
        self.check_scalar_prior(binding, txn, layer, prior, (context, entry))?;
        validate_values(input.mixed(), 2560)?;
        check_scalar_shapes(entry)?;
        Ok((context, entry, txn.residual_handoff_owner()?))
    }
    fn check_scalar_prior(
        &self,
        binding: &ModelBinding,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        prior: &ResidentQsaPrior<'ctx>,
        (context, entry): (&Context<'ctx>, &QsaResident),
    ) -> Result<()> {
        if !self.current.same_prior(prior)
            || layer != prior.layer()
            || prior.next_position() != txn.position().get()
            || !prior.0.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !Rc::ptr_eq(&entry.weights, &prior.0.provider)
        {
            return Err(Error::IdentityMismatch);
        }
        self.index.validate_context(context).map_err(driver)?;
        self.index.validate_checkpoint(&prior.0.index).map_err(driver)?;
        self.kv.validate_prefix(&prior.0.kv).map_err(driver)
    }
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn prepare_scalar<'source, 'lease, 'index, 'weights>(
        &'index mut self,
        binding: &ModelBinding,
        cache: &'weights DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &'source ResidualReady,
        prior: &ResidentQsaPrior<'ctx>,
        owner: &'lease mut OriginalQsaResidentScalarIndex<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaScalar<'source, 'lease, 'index, 'weights, 'ctx>> {
        let (context, entry, transaction) = self.scalar_guards(binding, cache, txn, layer, input, prior)?;
        let host = ScalarHost::gather(context, binding, cache, entry, input)?;
        let norms = cache.qsa_norms(entry)?;
        let selected = host.select(owner, (&mut self.index, &prior.0.index), norms, workspace)?;
        check_txn_input(txn, binding, input)?;
        cache.validate(binding)?;
        Ok(ResidentQsaScalar {
            binding: binding.identity(),
            context,
            layer,
            source: input,
            prior: prior.clone(),
            provider: entry.weights.clone(),
            transaction,
            gate: host.gate,
            selected,
            kv: &mut self.kv,
        })
    }
}
impl<'source, 'lease, 'index, 'weights, 'ctx> ResidentQsaScalar<'source, 'lease, 'index, 'weights, 'ctx> {
    fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        input: &ResidualReady,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        input.identity().validate(txn.token(), txn.position(), self.layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(self.layer.get()))?;
        txn.validate_projection_branch(&self.prior.0.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !std::ptr::eq(input, self.source)
            || !Rc::ptr_eq(&self.provider, &entry.weights)
            || !Rc::ptr_eq(&self.transaction, &txn.residual_handoff_owner()?)
            || self.prior.next_position() != txn.position().get()
            || self.selected.first_position() as u64 != txn.position().get()
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.gate, 6144)
    }
    /// The attention of the appended row over the completed buffers.
    fn attend(
        &mut self,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        attention: &mut QsaNativeDecode<'ctx>,
        append: &OriginalQsaMappedAppend,
    ) -> Result<Box<[f32]>> {
        self.selected
            .with_completed_buffers(|q, ids, steps| {
                let inputs = QsaAttentionInputs::new(q, ids, steps, 1)?;
                let actual = attention.attend_resident(workspace, self.kv, append.final_prefix(), &inputs)?;
                actual.into_values()
            })
            .map_err(driver)
    }
    fn gate_out(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        attended: &[f32],
        gate_owner: &mut QsaNativeGate<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Box<[f32]>> {
        let failed = cache.transport_failure_flag(binding, self.context)?;
        let provider = self.provider.as_ref();
        gate_and_out(binding, cache, self.context, provider, attended, &self.gate, gate_owner, workspace, &failed)
    }
    /// The device work of one scalar row: append, attend, gate and Out; the seal or the abort follows.
    fn run(
        &mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        input: &ResidualReady,
        (attention, stage, gate_owner): ScalarOwners<'_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<(Box<[f32]>, OriginalQsaMappedAppend)> {
        self.validate(binding, cache, txn, input)?;
        super::super::admit_budget(self.context)?;
        let append =
            self.kv.append_resident_decode(workspace, stage, &self.prior.0.kv, &self.selected).map_err(driver)?;
        let attended = self.attend(workspace, attention, &append)?;
        validate_values(&attended, 6144)?;
        let values = self.gate_out(binding, cache, &attended, gate_owner, workspace)?;
        self.validate(binding, cache, txn, input)?;
        validate_values(&values, 2560)?;
        Ok((values, append))
    }
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn complete(
        mut self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        input: &ResidualReady,
        attention: &mut QsaNativeDecode<'ctx>,
        stage: &mut OriginalQsaResidentTransport<'ctx>,
        gate_owner: &mut QsaNativeGate<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaScalarReady<'source, 'ctx>> {
        match self.run(binding, cache, txn, input, (attention, stage, gate_owner), workspace) {
            Err(primary) => {
                let index = self.selected.abort(workspace).map_err(driver);
                let kv = self.kv.rollback(workspace, &self.prior.0.kv).map_err(driver);
                let _ = (index, kv);
                Err(primary)
            }
            Ok((values, append)) => self.seal_ready(binding, cache, txn, workspace, (values, append)),
        }
    }
    fn seal_ready(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        (values, append): (Box<[f32]>, OriginalQsaMappedAppend),
    ) -> Result<ResidentQsaScalarReady<'source, 'ctx>> {
        let Self { binding: id, context, layer, source, prior, provider, transaction, selected, kv: journal, .. } =
            self;
        let index = selected.seal(workspace, 1).map_err(driver);
        let kv = journal.accept_prefix(workspace, &append, 1).map_err(driver);
        let (index, kv) = (index?, kv?);
        cache.validate(binding)?;
        cache.retained_context(binding, context)?;
        txn.validate_projection_branch(&prior.0.origin)?;
        let (owner, origin) = (prior.0.owner.clone(), prior.0.origin.clone());
        let next = mint(id.clone(), owner, origin, (layer, provider.clone()), (index, kv));
        let seal = ResidentQsaSeal { context, previous: prior, next, accepted: 1 };
        Ok(ResidentQsaScalarReady { binding: id, context, layer, source, provider, transaction, values, seal })
    }
}
impl<'source, 'ctx> ResidentQsaScalarReady<'source, 'ctx> {
    pub(in crate::qwen_forward) fn into_parts(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        input: &ResidualReady,
    ) -> Result<(TokenLayer, Box<[f32]>, ResidentQsaSeal<'ctx>)> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        input.identity().validate(txn.token(), txn.position(), self.layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(self.layer.get()))?;
        txn.validate_projection_branch(&self.seal.next.0.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        if !self.binding.matches(&binding.identity())
            || !std::ptr::eq(context, self.context)
            || !std::ptr::eq(input, self.source)
            || !Rc::ptr_eq(&self.provider, &entry.weights)
            || !Rc::ptr_eq(&self.transaction, &txn.residual_handoff_owner()?)
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(&self.values, 2560)?;
        Ok((input.identity(), self.values, self.seal))
    }
}
/// The role buffers of one gate-and-Out run: attended, gate, gated, Out.
type GateBuffers<'ctx> = [Option<DeviceBuffer<'ctx>>; 4];
fn upload_gate_inputs<'ctx>(
    buffers: &mut GateBuffers<'ctx>,
    context: &'ctx Context<'ctx>,
    (attended, gate): (&[f32], &[f32]),
    failed: &Cell<bool>,
) -> Result<()> {
    if failed.get() {
        return Err(Error::CudaExecution);
    }
    validate_values(attended, 6144)?;
    validate_values(gate, 6144)?;
    buffers[0] = Some(upload(context, attended)?);
    buffers[1] = Some(upload(context, gate)?);
    buffers[2] = Some(allocate(context, 6144)?);
    Ok(())
}
fn apply_gate<'ctx>(
    buffers: &mut GateBuffers<'ctx>,
    owner: &mut QsaNativeGate<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
) -> Result<()> {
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
fn project_gated_out<'ctx>(
    buffers: &mut GateBuffers<'ctx>,
    (binding, cache): (&ModelBinding, &DenseWeightCache<'ctx>),
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
) -> Result<Box<[f32]>> {
    // Entire attended tensor was finite before gate, and entire gated result
    // is finite BEFORE acquiring Out, so a later projection cannot mask it.
    let gated = download(buffers[2].as_ref().ok_or(Error::IdentityMismatch)?, 6144)?;
    validate_values(&gated, 6144)?;
    let entry = cache.qsa(binding, weights.layer())?;
    if !std::ptr::eq(entry.weights.as_ref(), weights) || weights.shape(QsaMatrixRole::Out) != (6144, 2560) {
        return Err(Error::IdentityMismatch);
    }
    let (matrix, kind) = cache.qsa_matrix(entry, QsaMatrixRole::Out)?;
    // This selected literal native profile only has Original quantized kinds;
    // BF16 must not silently become a different decode arithmetic fallback.
    if kind == QsaMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::QsaIndex));
    }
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
/// Release every role buffer; the first release failure is the one returned.
fn release_gate_buffers(buffers: GateBuffers<'_>) -> Result<()> {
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
#[allow(clippy::too_many_arguments)] // Actual role-specific weights and closed current finite inputs.
fn gate_and_out<'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    weights: &QsaWeights,
    attended: &[f32],
    gate: &[f32],
    owner: &mut QsaNativeGate<'ctx>,
    workspace: &mut NativeBatchWorkspace<'ctx>,
    failed: &Cell<bool>,
) -> Result<Box<[f32]>> {
    let mut buffers: GateBuffers<'ctx> = std::array::from_fn(|_| None);
    let operation = (|| {
        upload_gate_inputs(&mut buffers, context, (attended, gate), failed)?;
        apply_gate(&mut buffers, owner, workspace)?;
        project_gated_out(&mut buffers, (binding, cache), context, weights)
    })();
    let cleanup = release_gate_buffers(buffers);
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
