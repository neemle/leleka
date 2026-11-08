//! Genuine T1 native index continuation. Root owns target/verification wiring.
//! Projection math is the existing bound scalar producer, never prompt GEMM.
use super::{
    contract::{Error, LayerId, Result, TokenLayer},
    dense_weight_cache::{DenseWeightCache, QsaResident},
    gr::ResidualReady,
    qsa_index::{QsaLayerProjection, QsaPrior, driver_error, project, validate_values},
    qsa_prompt_index::PromptIndexDevices,
    session::QwenStepTxn,
};
use crate::model_binding::qwen4exp_input::{BindingIdentity, GrRole, ModelBinding, QsaMatrixRole, QsaWeights};
use leleka_cuda_driver::{
    Context, DeviceBuffer, QsaChunkRows, QsaIndexPrior, QsaPromptIndexPrefix, QsaPromptSelection,
};
use std::rc::Rc;
fn driver(error: leleka_cuda_driver::Error) -> Error {
    match error {
        leleka_cuda_driver::Error::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}
/// The model binding, dense weight cache and step transaction a decode index is built and checked against.
#[derive(Clone, Copy)]
pub(super) struct DecodeStepOwners<'a, 'ctx, 'session, 'driver> {
    pub(super) binding: &'a ModelBinding,
    pub(super) cache: &'a DenseWeightCache<'ctx>,
    pub(super) txn: &'a QwenStepTxn<'session, 'driver>,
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
    pub(super) fn prepare(
        owners: DecodeStepOwners<'_, 'ctx, '_, '_>,
        layer: LayerId,
        input: &'source ResidualReady,
        prior: &QsaPrior,
        devices: PromptIndexDevices<'lease, '_, 'ctx>,
    ) -> Result<Self> {
        let DecodeStepOwners { binding, cache, txn } = owners;
        Self::admit_step(binding, txn, layer, input, prior)?;
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = Self::checked_entry(cache, binding, layer)?;
        let txn_owner = txn.residual_handoff_owner()?;
        let rows = DecodeRows::project(context, binding, entry, input, cache)?;
        let gate = rows.gate()?;
        let selected = Self::select(devices, (txn, prior), cache, entry, &rows)?;
        let result = Self {
            binding: binding.identity(),
            context,
            layer,
            source: input,
            prior: prior.clone(),
            provider: entry.weights.clone(),
            txn_owner,
            gate,
            selected,
        };
        result.checked(binding, cache, txn, layer, input)
    }
    /// The step, the residual and the prior describe the same attention layer.
    fn admit_step(
        binding: &ModelBinding,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
        prior: &QsaPrior,
    ) -> Result<()> {
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), input.identity().position())?;
        input.identity().validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        // Only the actual empty position-zero prior may start a native cache.
        // A nonempty legacy FP16 prior is never reinterpreted as native INT8.
        if !prior.has_native_kv() && prior.next_position() != 0 {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), 2560)
    }
    fn checked_entry<'c>(
        cache: &'c DenseWeightCache<'ctx>,
        binding: &ModelBinding,
        layer: LayerId,
    ) -> Result<&'c QsaResident> {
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
        Ok(entry)
    }
    /// The index append and the block selection of the step's position on the prompt index workspace.
    fn select(
        devices: PromptIndexDevices<'lease, '_, 'ctx>,
        (txn, prior): (&QwenStepTxn<'_, '_>, &QsaPrior),
        cache: &DenseWeightCache<'ctx>,
        entry: &QsaResident,
        rows: &DecodeRows,
    ) -> Result<QsaPromptSelection<'lease, 'ctx>> {
        let PromptIndexDevices { owner, workspace } = devices;
        let (pooled, tail, dead) = prior.native_index_image()?;
        let p = u32::try_from(txn.position().get()).map_err(|_| Error::InvalidPosition)?;
        let gamma = cache.qsa_norms(entry)?;
        let DecodeRows { raw, k, v, qfull, iq } = rows;
        let prior = QsaIndexPrior { pooled: &pooled, tail: &tail, dead: &dead };
        let rows = QsaChunkRows {
            first_position: p,
            row_count: 1,
            raw_scores: raw,
            keys: k,
            values: v,
            full_query: qfull,
            index_query: iq,
        };
        owner.append_select_decode(prior, rows, gamma, workspace).map_err(driver)
    }
    /// The index is closed again when it does not validate against the step it was made for.
    fn checked(
        self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<Self> {
        if let Err(primary) = self.validate(binding, cache, txn, layer, input) {
            let _ = self.close();
            return Err(primary);
        }
        Ok(self)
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
        input.identity().validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(&self.prior, layer)?;
        self.check_current(binding, cache, txn, layer, input)?;
        validate_values(input.mixed(), 2560)?;
        validate_values(&self.gate, 6144)
    }
    /// The index was made for this binding, layer, residual and transaction, at the position it covers.
    fn check_current(
        &self,
        binding: &ModelBinding,
        cache: &DenseWeightCache<'_>,
        txn: &QwenStepTxn<'_, '_>,
        layer: LayerId,
        input: &ResidualReady,
    ) -> Result<()> {
        let context = cache.retained_context(binding, txn.cuda_context()?)?;
        let entry = cache.qsa(binding, layer.get())?;
        if !self.made_for(binding, layer, (context, input), entry)
            || !Rc::ptr_eq(&self.txn_owner, &txn.residual_handoff_owner()?)
            || !self.covers(txn)?
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    fn made_for(
        &self,
        binding: &ModelBinding,
        layer: LayerId,
        (context, input): (&Context<'_>, &ResidualReady),
        entry: &QsaResident,
    ) -> bool {
        self.binding.matches(&binding.identity())
            && self.layer == layer
            && std::ptr::eq(self.context, context)
            && std::ptr::eq(self.source, input)
            && Rc::ptr_eq(&self.provider, &entry.weights)
    }
    /// The selection is the one row at the transaction's position, ending right after it.
    fn covers(&self, txn: &QwenStepTxn<'_, '_>) -> Result<bool> {
        Ok(self.selected.rows() == 1
            && self.selected.first_position() as u64 == txn.position().get()
            && self.selected.final_index().end_position() as u64
                == txn.position().get().checked_add(1).ok_or(Error::Overflow)?)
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
        let result = self.selected.with_completed_kv(|k, v| Ok(f(k, v))).map_err(driver)?;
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
        let result = self.selected.with_completed_buffers(|q, ids, steps| Ok(f(q, ids, steps))).map_err(driver)?;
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
        self.selected.final_index().completed_prefix(1).map_err(driver)
    }
    pub(super) fn close(self) -> Result<()> {
        self.selected.close().map_err(driver)
    }
}

/// The five projections of the step's residual through the layer's bound scalar producer.
struct DecodeRows {
    raw: Box<[f32]>,
    k: Box<[f32]>,
    v: Box<[f32]>,
    qfull: Box<[f32]>,
    iq: Box<[f32]>,
}
impl DecodeRows {
    fn project(
        context: &Context<'_>,
        binding: &ModelBinding,
        entry: &QsaResident,
        input: &ResidualReady,
        cache: &DenseWeightCache<'_>,
    ) -> Result<Self> {
        // Each result is from the actual closed scalar CUDA projection producer.
        // No caller supplies bytes/floats as a completed role certificate.
        let layer = QsaLayerProjection { context, binding, weights: &entry.weights };
        let one = |role| project(layer, role, input.mixed(), Some(cache));
        let raw = one(QsaMatrixRole::IndexK)?;
        let k = one(QsaMatrixRole::K)?;
        let v = one(QsaMatrixRole::V)?;
        let qfull = one(QsaMatrixRole::Q)?;
        let iq = one(QsaMatrixRole::IndexQ)?;
        for (values, n) in [(&raw, 128), (&k, 512), (&v, 512), (&qfull, 12288), (&iq, 512)] {
            validate_values(values, n)?;
        }
        Ok(Self { raw, k, v, qfull, iq })
    }
    /// The gate half of every head of the full Q projection.
    fn gate(&self) -> Result<Box<[f32]>> {
        let mut gate = Vec::new();
        gate.try_reserve_exact(6144).map_err(|_| Error::InputAllocation)?;
        for head in 0..24 {
            gate.extend_from_slice(&self.qfull[head * 512 + 256..head * 512 + 512]);
        }
        validate_values(&gate, 6144)?;
        Ok(gate.into_boxed_slice())
    }
}
