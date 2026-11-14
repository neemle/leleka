//! Run of one scalar row on a resident QSA layer: append, attend over the selected blocks, gate and Out project,
//! then seal or abort. `ResidentQsaScalarReady` is consumed once, after an identity check.

use super::{
    BoundDense, Cell, Context, DenseWeightCache, Error, GateBuffers, GateDevices, GateRows, GrRole, LayerId,
    ModelBinding, NativeBatchWorkspace, OriginalQsaMappedAppend, QsaAttentionInputs, QsaNativeDecode, QsaNativeGate,
    QsaResident, QwenStepTxn, Rc, ResidentQsaScalar, ResidentQsaScalarReady, ResidentQsaSeal, ResidualReady, Result,
    ScalarOwners, ScalarStep, TargetStepOrigin, TokenLayer, allocate, driver, gate_and_out, mint, upload,
    validate_values,
};
use crate::qwen_forward::qsa_index::admit_budget;

/// The transaction, the input row and the projection branch agree with the layer before any lineage is looked at.
fn validate_scalar_row(
    binding: &ModelBinding,
    txn: &QwenStepTxn<'_, '_>,
    input: &ResidualReady,
    layer: LayerId,
    origin: &TargetStepOrigin,
) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    txn.validate_input(input.identity().token(), input.identity().position())?;
    input.identity().validate(txn.token(), txn.position(), layer)?;
    input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
    txn.validate_projection_branch(origin)
}
impl<'source, 'lease, 'index, 'weights, 'ctx> ResidentQsaScalar<'source, 'lease, 'index, 'weights, 'ctx> {
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        input: &ResidualReady,
    ) -> Result<()> {
        validate_scalar_row(binding, txn, input, self.layer, &self.prior.0.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        self.check_identity(binding, (context, entry), (txn, input))?;
        validate_values(&self.gate, 6144)
    }
    fn check_identity(
        &self,
        binding: &ModelBinding,
        (context, entry): (&Context<'_>, &QsaResident),
        (txn, input): (&QwenStepTxn<'_, '_>, &ResidualReady),
    ) -> Result<()> {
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
        Ok(())
    }
    /// The attention of the appended row over the completed buffers.
    pub(super) fn attend(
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
    pub(super) fn gate_out(
        &self,
        step: ScalarStep<'_, '_, '_, 'ctx>,
        attended: &[f32],
        devices: GateDevices<'_, 'ctx>,
    ) -> Result<Box<[f32]>> {
        let dense = BoundDense { binding: step.binding, cache: step.cache };
        let provider = self.provider.as_ref();
        gate_and_out(dense, self.context, provider, GateRows { attended, gate: &self.gate }, devices)
    }
    /// The device work of one scalar row: append, attend, gate and Out; the seal or the abort follows.
    pub(super) fn run(
        &mut self,
        step: ScalarStep<'_, '_, '_, 'ctx>,
        owners: ScalarOwners<'_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<(Box<[f32]>, OriginalQsaMappedAppend)> {
        let ScalarStep { binding, cache, txn, input } = step;
        let ScalarOwners { attention, stage, gate_owner } = owners;
        self.validate(binding, cache, txn, input)?;
        admit_budget(self.context)?;
        let append =
            self.kv.append_resident_decode(workspace, stage, &self.prior.0.kv, &self.selected).map_err(driver)?;
        let attended = self.attend(workspace, attention, &append)?;
        validate_values(&attended, 6144)?;
        let values = self.gate_out(step, &attended, GateDevices { owner: gate_owner, workspace: &mut *workspace })?;
        self.validate(binding, cache, txn, input)?;
        validate_values(&values, 2560)?;
        Ok((values, append))
    }
    pub(in crate::qwen_forward) fn complete(
        mut self,
        step: ScalarStep<'_, '_, '_, 'ctx>,
        owners: ScalarOwners<'_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaScalarReady<'source, 'ctx>> {
        match self.run(step, owners, &mut *workspace) {
            Err(primary) => {
                let index = self.selected.abort(workspace).map_err(driver);
                let kv = self.kv.rollback(workspace, &self.prior.0.kv).map_err(driver);
                let _ = (index, kv);
                Err(primary)
            }
            Ok((values, append)) => self.seal_ready(step, workspace, (values, append)),
        }
    }
    pub(super) fn seal_ready(
        self,
        step: ScalarStep<'_, '_, '_, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        (values, append): (Box<[f32]>, OriginalQsaMappedAppend),
    ) -> Result<ResidentQsaScalarReady<'source, 'ctx>> {
        let ScalarStep { binding, cache, txn, .. } = step;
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
        validate_scalar_row(binding, txn, input, self.layer, &self.seal.next.0.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, self.layer.get())?;
        self.check_identity(binding, (context, entry), (txn, input))?;
        validate_values(&self.values, 2560)?;
        Ok((input.identity(), self.values, self.seal))
    }
    fn check_identity(
        &self,
        binding: &ModelBinding,
        (context, entry): (&Context<'_>, &QsaResident),
        (txn, input): (&QwenStepTxn<'_, '_>, &ResidualReady),
    ) -> Result<()> {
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
pub(super) fn upload_gate_inputs<'ctx>(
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
pub(super) fn apply_gate<'ctx>(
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
