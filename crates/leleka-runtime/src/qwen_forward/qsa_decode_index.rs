//! Genuine T1 native index continuation. Root owns target/verification wiring.
//! Projection math is the existing bound scalar producer, never prompt GEMM.
use super::{
    contract::{Error, LayerId, Result, TokenLayer},
    dense_weight_cache::DenseWeightCache,
    gr::ResidualReady,
    qsa_index::{QsaPrior, driver_error, project, validate_values},
    session::QwenStepTxn,
};
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, ModelBinding, QsaMatrixRole, QsaWeights,
};
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeBatchWorkspace, QsaPromptIndexPrefix, QsaPromptIndexWorkspace,
    QsaPromptSelection,
};
use std::rc::Rc;
fn driver(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}
pub(super) struct QsaDecodeIndex<'source, 'lease, 'ctx> {
    binding: BindingIdentity,
    context: &'ctx Context<'ctx>,
    layer: LayerId,
    source: &'source ResidualReady,
    prior: QsaPrior,
    provider: Rc<QsaWeights>,
    txn_owner: Rc<()>,
    gate: Box<[f32]>,
    selected: QsaPromptSelection<'lease, 'ctx>,
}
impl<'source, 'lease, 'ctx> QsaDecodeIndex<'source, 'lease, 'ctx> {
    #[allow(clippy::too_many_arguments)] // Actual current transaction, immutable prior and two model owners.
    pub(super) fn prepare(
        binding: &ModelBinding,
        cache: &DenseWeightCache<'ctx>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &'source ResidualReady,
        prior: &QsaPrior,
        owner: &'lease mut QsaPromptIndexWorkspace<'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
    ) -> Result<Self> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        // Only the actual empty position-zero prior may start a native cache.
        // A nonempty legacy FP16 prior is never reinterpreted as native INT8.
        if !prior.has_native_kv() && prior.next_position() != 0 {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !entry.weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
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
        let txn_owner = txn.residual_handoff_owner()?;
        // Each result is from the actual closed scalar CUDA projection producer.
        // No caller supplies bytes/floats as a completed role certificate.
        let raw = project(
            context,
            binding,
            &entry.weights,
            QsaMatrixRole::IndexK,
            input.mixed(),
            Some(cache),
        )?;
        let k = project(
            context,
            binding,
            &entry.weights,
            QsaMatrixRole::K,
            input.mixed(),
            Some(cache),
        )?;
        let v = project(
            context,
            binding,
            &entry.weights,
            QsaMatrixRole::V,
            input.mixed(),
            Some(cache),
        )?;
        let qfull = project(
            context,
            binding,
            &entry.weights,
            QsaMatrixRole::Q,
            input.mixed(),
            Some(cache),
        )?;
        let iq = project(
            context,
            binding,
            &entry.weights,
            QsaMatrixRole::IndexQ,
            input.mixed(),
            Some(cache),
        )?;
        for (values, n) in [
            (&raw, 128),
            (&k, 512),
            (&v, 512),
            (&qfull, 12288),
            (&iq, 512),
        ] {
            validate_values(values, n)?;
        }
        let mut gate = Vec::new();
        gate.try_reserve_exact(6144)
            .map_err(|_| Error::InputAllocation)?;
        for head in 0..24 {
            gate.extend_from_slice(&qfull[head * 512 + 256..head * 512 + 512]);
        }
        validate_values(&gate, 6144)?;
        let (pooled, tail, dead) = prior.native_index_image()?;
        let p = u32::try_from(txn.position().get()).map_err(|_| Error::InvalidPosition)?;
        let gamma = cache.qsa_norms(entry)?;
        let selected = owner
            .append_select_decode(
                p, &pooled, &tail, &dead, &raw, &k, &v, &qfull, &iq, gamma, workspace,
            )
            .map_err(driver)?;
        let result = Self {
            binding: binding.identity(),
            context,
            layer,
            source: input,
            prior: prior.clone(),
            provider: entry.weights.clone(),
            txn_owner,
            gate: gate.into_boxed_slice(),
            selected,
        };
        if let Err(primary) = result.validate(binding, cache, txn, layer, input) {
            let _ = result.close();
            return Err(primary);
        }
        Ok(result)
    }
    pub(super) fn validate(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(&self.prior, layer)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.binding.matches(&binding.identity())
            || self.layer != layer
            || !std::ptr::eq(self.context, context)
            || !std::ptr::eq(self.source, input)
            || !Rc::ptr_eq(&self.provider, &entry.weights)
            || !Rc::ptr_eq(&self.txn_owner, &txn.residual_handoff_owner()?)
            || self.selected.rows() != 1
            || self.selected.first_position() as u64 != txn.position().get()
            || self.selected.final_index().end_position() as u64
                != txn.position().get().checked_add(1).ok_or(Error::Overflow)?
        {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)?;
        validate_values(&self.gate, 6144)
    }
    pub(super) fn source(&self) -> &'source ResidualReady {
        self.source
    }
    pub(super) fn identity(&self) -> TokenLayer {
        self.source.identity()
    }
    pub(super) fn gate(&self) -> &[f32] {
        &self.gate
    }
    pub(super) fn with_completed_kv<R>(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        f: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<R>,
    ) -> Result<R> {
        self.validate(binding, cache, txn, self.layer, self.source)?;
        let result = self
            .selected
            .with_completed_kv(|k, v| Ok(f(k, v)))
            .map_err(driver)?;
        let health = self.validate(binding, cache, txn, self.layer, self.source);
        match result {
            Err(primary) => Err(primary),
            Ok(value) => {
                health?;
                Ok(value)
            }
        }
    }
    pub(super) fn with_completed_buffers<R>(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        f: impl FnOnce(&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>) -> Result<R>,
    ) -> Result<R> {
        self.validate(binding, cache, txn, self.layer, self.source)?;
        let result = self
            .selected
            .with_completed_buffers(|q, ids, steps| Ok(f(q, ids, steps)))
            .map_err(driver)?;
        let health = self.validate(binding, cache, txn, self.layer, self.source);
        match result {
            Err(primary) => Err(primary),
            Ok(value) => {
                health?;
                Ok(value)
            }
        }
    }
    pub(super) fn prefix_for_txn<'a>(
        &'a self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
    ) -> Result<QsaPromptIndexPrefix<'a>> {
        self.validate(binding, cache, txn, self.layer, self.source)?;
        self.selected
            .final_index()
            .completed_prefix(1)
            .map_err(driver)
    }
    pub(super) fn close(self) -> Result<()> {
        self.selected.close().map_err(driver)
    }
}
