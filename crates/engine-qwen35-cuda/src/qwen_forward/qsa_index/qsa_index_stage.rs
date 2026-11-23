//! `QsaIndexStage::prepare`: the QSA preparation of one token step (query, gate, KV append, selected block ids).
//! Projects the host rows or the native prompt row, then builds the next prior as a pending candidate that is
//! published only at token commit. Admission checks the binding, layer, position and residual input first.

#[cfg(all(test, target_arch = "x86_64"))]
use super::combined_qsa_observer;
use super::{
    Context, DenseWeightCache, DeviceBuffer, Error, GrRole, LayerId, ModelBinding, Norm, Position, ProjectionSources,
    QGate, QsaIndexStage, QsaLayerProjection, QsaMatrixRole, QsaPending, QsaPrepareRequest, QsaPrepared, QsaPrior,
    QsaSelectionRequest, QsaWeights, QwenStepTxn, Rc, ResidualReady, Result, admit_budget, append, binding_error, norm,
    pack, project_input, rope, select, split, validate_ids, validate_values,
};
use crate::qwen_forward::prompt_device_rows::PromptWeights;
use crate::qwen_forward::q6_attention_columns::{ColumnKey, RowAdmission};
use crate::qwen_forward::qsa_prefill_batch::AttentionRow;

impl QsaIndexStage {
    pub(in super::super) fn prepare(
        request: QsaPrepareRequest<'_>,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaPrepared> {
        Self::prepare_impl(request, txn, cache, None)
    }
    // Closed actual producer and causal state capability.
    pub(in super::super) fn prepare_projected(
        request: QsaPrepareRequest<'_>,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        columns: &mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>],
    ) -> Result<QsaPrepared> {
        if columns.len() > 3 {
            return Err(Error::InvalidDimension);
        }
        for (index, row) in columns.iter().enumerate() {
            if row.role() == super::super::q6_attention_columns::Role::GdnQkv
                || columns[..index].iter().any(|prior| prior.role() == row.role())
            {
                return Err(Error::IdentityMismatch);
            }
            let admission = RowAdmission { binding: request.binding, cache, txn };
            row.validate(&admission, request.input, ColumnKey { layer: request.layer, role: row.role() })?;
        }
        Self::prepare_impl(request, txn, Some(cache), Some(columns))
    }
    // Additional private certified projection rows only.
    pub(super) fn prepare_impl(
        request: QsaPrepareRequest<'_>,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
        columns: Option<&mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>]>,
    ) -> Result<QsaPrepared> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Qsa);
        let p = Self::admit(request, txn)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let QsaPrepareRequest { binding, layer, input, pos, prior } = request;
        let (weights, norms) = Self::layer_weights(binding, layer, cache)?;
        let prep = QsaPrep { binding, layer, input, prior, context, pos, p, weights, norms };
        Self::prepare_host_rows(prep, txn, cache, columns)
    }
    /// The projections of the host rows (or of the certified private columns), in the original order.
    fn prepare_host_rows(
        prep: QsaPrep<'_, '_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        cache: Option<&DenseWeightCache<'_>>,
        mut columns: Option<&mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>]>,
    ) -> Result<QsaPrepared> {
        let lease = cache.map(|c| c.qsa_input(prep.binding, prep.layer.get(), prep.context, prep.input.mixed()));
        let input_lease = lease.transpose()?;
        let sources = ProjectionSources { cache, lease: input_lease.as_ref() };
        let raw = prep.project(QsaMatrixRole::IndexK, sources)?;
        let k = prep.project_column(QsaMatrixRole::K, txn, sources, columns.as_deref_mut())?;
        let v = prep.project_column(QsaMatrixRole::V, txn, sources, columns.as_deref_mut())?;
        let pending = prep.key_stage(&raw, &k, &v)?;
        let candidate = pending.next.clone();
        let full = prep.project_column(QsaMatrixRole::Q, txn, sources, columns)?;
        let query = prep.query_stage(&full)?;
        let ids = prep.index_ids(sources, &candidate)?;
        drop(input_lease);
        Ok(prep.prepared(query, ids, candidate, pending))
    }
    // Closed native prompt product; old prepare_impl remains exact.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn prepare_native(
        request: QsaPrepareRequest<'_>,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        native: &mut super::super::qsa_prefill_batch::NativeProjectionRow<'_, '_>,
    ) -> Result<QsaPrepared> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope =
            crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Qsa);
        let QsaPrepareRequest { binding, layer, input, pos, prior } = request;
        native.validate_fresh(PromptWeights::new(binding, cache), txn, AttentionRow { layer, input })?;
        let p = Self::admit(request, txn)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let (weights, norms) = Self::layer_weights(binding, layer, Some(cache))?;
        let prep = QsaPrep { binding, layer, input, prior, context, pos, p, weights, norms };
        Self::prepare_native_rows(prep, txn, cache, native)
    }
    /// The projections come out of the native prompt row, in the original order.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn prepare_native_rows(
        prep: QsaPrep<'_, '_, '_>,
        txn: &QwenStepTxn<'_, '_>,
        cache: &DenseWeightCache<'_>,
        native: &mut super::super::qsa_prefill_batch::NativeProjectionRow<'_, '_>,
    ) -> Result<QsaPrepared> {
        let (binding, layer, input) = (prep.binding, prep.layer, prep.input);
        let (weights, row) = (PromptWeights::new(binding, cache), AttentionRow { layer, input });
        let mut take = |role| native.take(weights, txn, row, role);
        let raw = take(QsaMatrixRole::IndexK)?;
        let k = take(QsaMatrixRole::K)?;
        let v = take(QsaMatrixRole::V)?;
        let pending = prep.key_stage(&raw, &k, &v)?;
        let candidate = pending.next.clone();
        let full = take(QsaMatrixRole::Q)?;
        let query = prep.query_stage(&full)?;
        let iq = prep.index_query(&take(QsaMatrixRole::IndexQ)?)?;
        let ids = prep.select_ids(Some(cache), &candidate, &iq)?;
        Ok(prep.prepared(query, ids, candidate, pending))
    }
    /// The step, the residual and the prior describe the same attention layer at `pos`; returns the position as u32.
    fn admit(request: QsaPrepareRequest<'_>, txn: &mut QwenStepTxn) -> Result<u32> {
        let QsaPrepareRequest { binding, layer, input, pos, prior } = request;
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), pos)?;
        input.identity().validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        let p = u32::try_from(pos.get()).map_err(|_| Error::InvalidPosition)?;
        if u64::from(p) >= binding.input_constants().bound_cells() {
            return Err(Error::InvalidPosition);
        }
        validate_values(input.mixed(), 2560)?;
        Ok(p)
    }
    /// The layer's QSA weights (the cache's resident ones when there is a cache) and their resident norms.
    fn layer_weights<'n, 'x>(
        binding: &ModelBinding,
        layer: LayerId,
        cache: Option<&'n DenseWeightCache<'x>>,
    ) -> Result<(Rc<QsaWeights>, Option<[&'n DeviceBuffer<'x>; 4]>)> {
        let resident = cache.map(|c| c.qsa(binding, layer.get())).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(binding.qsa_weights(layer.get()).map_err(binding_error)?)
        };
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let norms = cache.zip(resident).map(|(c, r)| c.qsa_norms(r)).transpose()?;
        Ok((weights, norms))
    }
}

/// What the host-row and the native-row prepare paths share once their step is admitted.
struct QsaPrep<'a, 'd, 'x> {
    binding: &'a ModelBinding,
    layer: LayerId,
    input: &'a ResidualReady,
    prior: &'a QsaPrior,
    context: &'a Context<'d>,
    pos: Position,
    p: u32,
    weights: Rc<QsaWeights>,
    norms: Option<[&'a DeviceBuffer<'x>; 4]>,
}
impl QsaPrep<'_, '_, '_> {
    fn layer_projection(&self) -> QsaLayerProjection<'_, '_> {
        QsaLayerProjection { context: self.context, binding: self.binding, weights: &self.weights }
    }
    fn project(&self, role: QsaMatrixRole, sources: ProjectionSources<'_, '_, '_, '_, '_>) -> Result<Box<[f32]>> {
        project_input(self.layer_projection(), role, self.input.mixed(), sources)
    }
    /// The role's column: taken from the certified private projection row when the caller lends one, else projected.
    fn project_column(
        &self,
        role: QsaMatrixRole,
        txn: &QwenStepTxn<'_, '_>,
        sources: ProjectionSources<'_, '_, '_, '_, '_>,
        columns: Option<&mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>]>,
    ) -> Result<Box<[f32]>> {
        use super::super::q6_attention_columns::Role;
        let expected = match role {
            QsaMatrixRole::Q => Role::QsaQ,
            QsaMatrixRole::K => Role::QsaK,
            QsaMatrixRole::V => Role::QsaV,
            _ => return Err(Error::IdentityMismatch),
        };
        if let Some(row) = columns.and_then(|rows| rows.iter_mut().find(|row| row.role() == expected)) {
            let cache = sources.cache.ok_or(Error::IdentityMismatch)?;
            let entry = cache.qsa(self.binding, self.weights.layer())?;
            if !std::ptr::eq(entry.weights.as_ref(), &*self.weights) {
                return Err(Error::IdentityMismatch);
            }
            let admission = RowAdmission { binding: self.binding, cache, txn };
            let key = ColumnKey { layer: self.input.identity().layer(), role: expected };
            return row.take(&admission, self.input, key);
        }
        self.project(role, sources)
    }
    /// The key and value rows of the step packed into the next prior: the pending append of the layer's cache.
    fn key_stage(&self, raw: &[f32], k: &[f32], v: &[f32]) -> Result<QsaPending> {
        let (context, weights, p, norms) = (self.context, &self.weights, self.p, self.norms);
        let k = norm(context, k, weights.k_norm(), Norm::K, norms.map(|v| v[1]))?;
        let k = rope(context, &k, p, Norm::K)?;
        let (kh, vh) = pack(context, &k, v)?;
        let index = append(context, (raw, weights.index_k_norm()), &self.prior.raw_prior()?, p, norms.map(|v| v[3]))?;
        QsaPending::new(self.prior, self.input.identity(), &kh, &vh, &index)
    }
    /// The query and the gate out of the full Q projection.
    fn query_stage(&self, full: &[f32]) -> Result<QGate> {
        let (q, gate) = split(self.context, full)?;
        let q = norm(self.context, &q, self.weights.q_norm(), Norm::Q, self.norms.map(|v| v[0]))?;
        Ok((rope(self.context, &q, self.p, Norm::Q)?, gate))
    }
    /// The index query projected, normed and rotated, and the blocks it selects over the candidate.
    fn index_ids(&self, sources: ProjectionSources<'_, '_, '_, '_, '_>, candidate: &QsaPrior) -> Result<Box<[i32]>> {
        let iq = self.index_query(&self.project(QsaMatrixRole::IndexQ, sources)?)?;
        self.select_ids(sources.cache, candidate, &iq)
    }
    fn index_query(&self, iq: &[f32]) -> Result<Box<[f32]>> {
        let iq = norm(self.context, iq, self.weights.index_q_norm(), Norm::Index, self.norms.map(|v| v[2]))?;
        rope(self.context, &iq, self.p, Norm::Index)
    }
    /// The selected blocks: by the cache's resident keys when there is one, else by the candidate's own keys.
    fn select_ids(&self, cache: Option<&DenseWeightCache<'_>>, candidate: &QsaPrior, iq: &[f32]) -> Result<Box<[i32]>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let cache = if combined_qsa_observer::bypass() { None } else { cache };
        let ids = if let Some(cache) = cache {
            cache.qsa_select(
                self.binding,
                self.context,
                QsaSelectionRequest { candidate, index_query: iq, position: self.p },
            )?
        } else {
            select(self.context, &candidate.score_keys()?, &candidate.0.dead, iq, self.p)?
        };
        validate_ids(&ids, self.pos.get() + 1, self.binding.input_constants().bound_cells())?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        combined_qsa_observer::selected(cache.is_some());
        Ok(ids)
    }
    fn prepared(self, query: QGate, ids: Box<[i32]>, candidate: QsaPrior, pending: QsaPending) -> QsaPrepared {
        let (q, gate) = query;
        QsaPrepared {
            binding: self.binding.identity(),
            identity: self.input.identity(),
            q,
            gate,
            ids,
            candidate,
            weights: self.weights,
            pending: Some(pending),
        }
    }
}
