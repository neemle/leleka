//! Genuine current scalar target/MTP continuation of the same live resident
//! layer. Old scalar projection/gate/Out math is retained; no index/page image.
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
impl<'ctx> ResidentQsaLayer<'ctx> {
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
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        input.identity().validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_projection_branch(&prior.0.origin)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        cache.validate(binding)?;
        let entry = cache.qsa(binding, layer.get())?;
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
        self.kv.validate_prefix(&prior.0.kv).map_err(driver)?;
        validate_values(input.mixed(), 2560)?;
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
        let transaction = txn.residual_handoff_owner()?;
        let raw = project(context, binding, &entry.weights, QsaMatrixRole::IndexK, input.mixed(), Some(cache))?;
        let k = project(context, binding, &entry.weights, QsaMatrixRole::K, input.mixed(), Some(cache))?;
        let v = project(context, binding, &entry.weights, QsaMatrixRole::V, input.mixed(), Some(cache))?;
        let qfull = project(context, binding, &entry.weights, QsaMatrixRole::Q, input.mixed(), Some(cache))?;
        let iq = project(context, binding, &entry.weights, QsaMatrixRole::IndexQ, input.mixed(), Some(cache))?;
        for (values, n) in [(&raw, 128), (&k, 512), (&v, 512), (&qfull, 12288), (&iq, 512)] {
            validate_values(values, n)?;
        }
        let mut gate = Vec::new();
        gate.try_reserve_exact(6144).map_err(|_| Error::InputAllocation)?;
        for head in 0..24 {
            gate.extend_from_slice(&qfull[head * 512 + 256..head * 512 + 512]);
        }
        validate_values(&gate, 6144)?;

        let selected = owner
            .prepare(&mut self.index, &prior.0.index, &raw, &k, &v, &qfull, &iq, cache.qsa_norms(entry)?, workspace)
            .map_err(driver)?;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        cache.validate(binding)?;
        Ok(ResidentQsaScalar {
            binding: binding.identity(),
            context,
            layer,
            source: input,
            prior: prior.clone(),
            provider: entry.weights.clone(),
            transaction,
            gate: gate.into_boxed_slice(),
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
        let operation = (|| -> Result<(Box<[f32]>, OriginalQsaMappedAppend)> {
            self.validate(binding, cache, txn, input)?;
            super::super::admit_budget(self.context)?;
            let append =
                self.kv.append_resident_decode(workspace, stage, &self.prior.0.kv, &self.selected).map_err(driver)?;
            let attended = self
                .selected
                .with_completed_buffers(|q, ids, steps| {
                    let inputs = QsaAttentionInputs::new(q, ids, steps, 1)?;
                    let actual = attention.attend_resident(workspace, self.kv, append.final_prefix(), &inputs)?;
                    actual.into_values()
                })
                .map_err(driver)?;
            validate_values(&attended, 6144)?;
            let failed = cache.transport_failure_flag(binding, self.context)?;
            let values = gate_and_out(
                binding,
                cache,
                self.context,
                self.provider.as_ref(),
                &attended,
                &self.gate,
                gate_owner,
                workspace,
                &failed,
            )?;
            self.validate(binding, cache, txn, input)?;
            validate_values(&values, 2560)?;
            Ok((values, append))
        })();
        match operation {
            Err(primary) => {
                let index = self.selected.abort(workspace).map_err(driver);
                let kv = self.kv.rollback(workspace, &self.prior.0.kv).map_err(driver);
                let _ = (index, kv);
                Err(primary)
            }
            Ok((values, append)) => {
                let index = self.selected.seal(workspace, 1).map_err(driver);
                let kv = self.kv.accept_prefix(workspace, &append, 1).map_err(driver);
                let index = index?;
                let kv = kv?;
                cache.validate(binding)?;
                cache.retained_context(binding, self.context)?;
                txn.validate_projection_branch(&self.prior.0.origin)?;
                let next = ResidentQsaPrior(Rc::new(Prior {
                    binding: self.binding.clone(),
                    owner: self.prior.0.owner.clone(),
                    origin: self.prior.0.origin.clone(),
                    layer: self.layer,
                    provider: self.provider.clone(),
                    index,
                    kv,
                }));
                let seal = ResidentQsaSeal { context: self.context, previous: self.prior, next, accepted: 1 };
                Ok(ResidentQsaScalarReady {
                    binding: self.binding,
                    context: self.context,
                    layer: self.layer,
                    source: self.source,
                    provider: self.provider,
                    transaction: self.transaction,
                    values,
                    seal,
                })
            }
        }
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
    let mut buffers: [Option<DeviceBuffer<'ctx>>; 4] = std::array::from_fn(|_| None);
    let operation = (|| {
        if failed.get() {
            return Err(Error::CudaExecution);
        }
        validate_values(attended, 6144)?;
        validate_values(gate, 6144)?;
        buffers[0] = Some(upload(context, attended)?);
        buffers[1] = Some(upload(context, gate)?);
        buffers[2] = Some(allocate(context, 6144)?);
        {
            let (inputs, outputs) = buffers.split_at_mut(2);
            owner
                .apply(
                    workspace,
                    inputs[0].as_ref().ok_or(Error::IdentityMismatch)?,
                    inputs[1].as_ref().ok_or(Error::IdentityMismatch)?,
                    outputs[0].as_mut().ok_or(Error::IdentityMismatch)?,
                )
                .map_err(driver)?;
        }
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
    })();
    let mut cleanup = Ok(());
    for buffer in buffers.into_iter().flatten() {
        if let Err(error) = buffer.release().map_err(driver) {
            if cleanup.is_ok() {
                cleanup = Err(error);
            }
        }
    }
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
