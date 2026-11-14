//! Admission of one scalar row (target or MTP) on a resident QSA layer: host gather and block selection, the guards
//! of the step, the lineage and the weights, and `prepare_scalar`, before any device work.

use super::{
    Context, DenseWeightCache, DeviceBuffer, Error, GrRole, LayerId, ModelBinding, NativeBatchWorkspace,
    OriginalQsaIndexCheckpoint, OriginalQsaResidentIndex, OriginalQsaResidentScalarIndex,
    OriginalQsaResidentScalarSelection, QsaMatrixRole, QsaResident, QwenStepTxn, Rc, ResidentContinuation,
    ResidentQsaLayer, ResidentQsaPrior, ResidentQsaScalar, ResidualReady, Result, ScalarContinuation, ScalarHost,
    ScalarStep, ScalarStepRows, device_error, project, validate_values,
};

pub(super) fn driver(e: leleka_cuda_driver::Error) -> Error {
    device_error(e)
}
impl ScalarHost {
    pub(super) fn gather(
        context: &Context<'_>,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        entry: &QsaResident,
        input: &ResidualReady,
    ) -> Result<Self> {
        let layer = crate::qwen_forward::qsa_index::QsaLayerProjection { context, binding, weights: &entry.weights };
        let at = |role| project(layer, role, input.mixed(), Some(cache));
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
    pub(super) fn select<'lease, 'index, 'weights, 'ctx>(
        &self,
        owner: &'lease mut OriginalQsaResidentScalarIndex<'ctx>,
        (resident, prior): (&'index mut OriginalQsaResidentIndex<'ctx>, &OriginalQsaIndexCheckpoint<'ctx>),
        norms: [&'weights DeviceBuffer<'ctx>; 4],
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<OriginalQsaResidentScalarSelection<'lease, 'index, 'weights, 'ctx>> {
        owner
            .prepare(
                ResidentContinuation { resident, prior },
                ScalarStepRows { raw: &self.raw, k: &self.k, v: &self.v, qfull: &self.qfull, index_q: &self.iq },
                norms,
                workspace,
            )
            .map_err(driver)
    }
}
pub(super) fn scalar_gate(qfull: &[f32]) -> Result<Box<[f32]>> {
    let mut gate = Vec::new();
    gate.try_reserve_exact(6144).map_err(|_| Error::InputAllocation)?;
    for head in 0..24 {
        gate.extend_from_slice(&qfull[head * 512 + 256..head * 512 + 512]);
    }
    validate_values(&gate, 6144)?;
    Ok(gate.into_boxed_slice())
}
pub(super) fn check_txn_input(txn: &QwenStepTxn<'_, '_>, binding: &ModelBinding, input: &ResidualReady) -> Result<()> {
    txn.validate_binding(&binding.identity())?;
    txn.validate_input(input.identity().token(), input.identity().position())
}
pub(super) fn check_scalar_txn(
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
pub(super) fn check_scalar_shapes(entry: &QsaResident) -> Result<()> {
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
    pub(super) fn scalar_guards<'w>(
        &self,
        step: ScalarStep<'_, 'w, '_, 'ctx>,
        continuation: ScalarContinuation<'_, 'ctx>,
    ) -> Result<(&'ctx Context<'ctx>, &'w QsaResident, Rc<()>)> {
        let ScalarStep { binding, cache, txn, input } = step;
        let ScalarContinuation { layer, prior } = continuation;
        check_scalar_txn(txn, binding, input, layer, prior)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        cache.validate(binding)?;
        let entry = cache.qsa(binding, layer.get())?;
        self.check_scalar_prior(step, continuation, (context, entry))?;
        validate_values(input.mixed(), 2560)?;
        check_scalar_shapes(entry)?;
        Ok((context, entry, txn.residual_handoff_owner()?))
    }
    pub(super) fn check_scalar_prior(
        &self,
        step: ScalarStep<'_, '_, '_, 'ctx>,
        continuation: ScalarContinuation<'_, 'ctx>,
        (context, entry): (&Context<'ctx>, &QsaResident),
    ) -> Result<()> {
        let ScalarStep { binding, txn, .. } = step;
        let ScalarContinuation { layer, prior } = continuation;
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
    pub(in crate::qwen_forward) fn prepare_scalar<'source, 'lease, 'index, 'weights>(
        &'index mut self,
        step: ScalarStep<'_, 'weights, 'source, 'ctx>,
        continuation: ScalarContinuation<'_, 'ctx>,
        owner: &'lease mut OriginalQsaResidentScalarIndex<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<ResidentQsaScalar<'source, 'lease, 'index, 'weights, 'ctx>> {
        let ScalarStep { binding, cache, txn, input } = step;
        let ScalarContinuation { layer, prior } = continuation;
        let (context, entry, transaction) = self.scalar_guards(step, continuation)?;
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
