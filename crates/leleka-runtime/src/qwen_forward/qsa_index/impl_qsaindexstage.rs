//! Moved out of the parent module by STRA-338: impl QsaIndexStage.

#[allow(unused_imports)]
use super::*;

impl QsaIndexStage {
    pub(in super::super) fn prepare(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<QsaPrepared> {
        Self::prepare_impl(binding, layer, input, pos, prior, txn, cache, None)
    }
    #[allow(clippy::too_many_arguments)] // Closed actual producer and causal state capability.
    pub(in super::super) fn prepare_projected(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        columns: &mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>],
    ) -> Result<QsaPrepared> {
        if columns.len() > 3 {
            return Err(Error::InvalidDimension);
        }
        for (index, row) in columns.iter().enumerate() {
            if row.role() == super::super::q6_attention_columns::Role::GdnQkv
                || columns[..index]
                    .iter()
                    .any(|prior| prior.role() == row.role())
            {
                return Err(Error::IdentityMismatch);
            }
            row.validate(binding, cache, txn, layer, input, row.role())?;
        }
        Self::prepare_impl(
            binding,
            layer,
            input,
            pos,
            prior,
            txn,
            Some(cache),
            Some(columns),
        )
    }
    #[allow(clippy::too_many_arguments)] // Additional private certified projection rows only.
    pub(super) fn prepare_impl(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: Option<&DenseWeightCache<'_>>,
        mut columns: Option<&mut [super::super::q6_attention_columns::ProjectionRow<'_, '_>]>,
    ) -> Result<QsaPrepared> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Qsa,
        );
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), pos)?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        let p = u32::try_from(pos.get()).map_err(|_| Error::InvalidPosition)?;
        if p as usize >= context() {
            return Err(Error::InvalidPosition);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let resident = cache.map(|c| c.qsa(binding, layer.get())).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(binding.qsa_weights(layer.get()).map_err(binding_error)?)
        };
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let norms = cache
            .zip(resident)
            .map(|(c, r)| c.qsa_norms(r))
            .transpose()?;
        let input_lease = cache
            .map(|c| c.qsa_input(binding, layer.get(), context, input.mixed()))
            .transpose()?;
        let raw = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::IndexK,
            input.mixed(),
            cache,
            input_lease.as_ref(),
        )?;
        let k = project_input_columns(
            context,
            binding,
            &weights,
            QsaMatrixRole::K,
            input,
            txn,
            cache,
            input_lease.as_ref(),
            columns.as_deref_mut(),
        )?;
        let v = project_input_columns(
            context,
            binding,
            &weights,
            QsaMatrixRole::V,
            input,
            txn,
            cache,
            input_lease.as_ref(),
            columns.as_deref_mut(),
        )?;
        let k = norm(context, &k, weights.k_norm(), Norm::K, norms.map(|v| v[1]))?;
        let k = rope(context, &k, p, Norm::K)?;
        let (kh, vh) = pack(context, &k, &v)?;
        let index = append(
            context,
            &raw,
            weights.index_k_norm(),
            &prior.raw_prior()?,
            p,
            norms.map(|v| v[3]),
        )?;
        let pending = QsaPending::new(prior, input.identity(), &kh, &vh, &index)?;
        let candidate = pending.next.clone();
        let full = project_input_columns(
            context,
            binding,
            &weights,
            QsaMatrixRole::Q,
            input,
            txn,
            cache,
            input_lease.as_ref(),
            columns,
        )?;
        let (q, gate) = split(context, &full)?;
        let q = norm(context, &q, weights.q_norm(), Norm::Q, norms.map(|v| v[0]))?;
        let q = rope(context, &q, p, Norm::Q)?;
        let iq = project_input(
            context,
            binding,
            &weights,
            QsaMatrixRole::IndexQ,
            input.mixed(),
            cache,
            input_lease.as_ref(),
        )?;
        let iq = norm(
            context,
            &iq,
            weights.index_q_norm(),
            Norm::Index,
            norms.map(|v| v[2]),
        )?;
        let iq = rope(context, &iq, p, Norm::Index)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let cache = if combined_qsa_observer::bypass() {
            None
        } else {
            cache
        };
        let ids = if let Some(cache) = cache {
            cache.qsa_select(binding, context, &candidate, &iq, p)?
        } else {
            select(context, &candidate.score_keys()?, &candidate.0.dead, &iq, p)?
        };
        validate_ids(&ids, pos.get() + 1)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        combined_qsa_observer::selected(cache.is_some());
        drop(input_lease);
        Ok(QsaPrepared {
            binding: binding.identity(),
            identity: input.identity(),
            q,
            gate,
            ids,
            candidate,
            weights,
            pending: Some(pending),
        })
    }
    #[allow(clippy::too_many_arguments)] // Closed native prompt product; old prepare_impl remains exact.
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in super::super) fn prepare_native(
        binding: &ModelBinding,
        layer: LayerId,
        input: &ResidualReady,
        pos: Position,
        prior: &QsaPrior,
        txn: &mut QwenStepTxn,
        cache: &DenseWeightCache<'_>,
        native: &mut super::super::qsa_prefill_batch::NativeProjectionRow<'_, '_>,
    ) -> Result<QsaPrepared> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Qsa,
        );
        native.validate_fresh(binding, cache, txn, layer, input)?;
        let cache = Some(cache);
        txn.validate_binding(&binding.identity())?;
        txn.validate_input(input.identity().token(), pos)?;
        input
            .identity()
            .validate(txn.token(), txn.position(), layer)?;
        input.validate_origin(&binding.identity(), GrRole::Attention(layer.get()))?;
        txn.validate_qsa_prior(prior, layer)?;
        let p = u32::try_from(pos.get()).map_err(|_| Error::InvalidPosition)?;
        if p as usize >= context() {
            return Err(Error::InvalidPosition);
        }
        validate_values(input.mixed(), 2560)?;
        let context = txn.cuda_context()?;
        admit_budget(context)?;
        let resident = cache.map(|c| c.qsa(binding, layer.get())).transpose()?;
        let weights = if let Some(r) = resident {
            r.weights.clone()
        } else {
            std::rc::Rc::new(binding.qsa_weights(layer.get()).map_err(binding_error)?)
        };
        if !weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        let norms = cache
            .zip(resident)
            .map(|(c, r)| c.qsa_norms(r))
            .transpose()?;
        let raw = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::IndexK)?;
        let k = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::K)?;
        let v = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::V)?;
        let k = norm(context, &k, weights.k_norm(), Norm::K, norms.map(|v| v[1]))?;
        let k = rope(context, &k, p, Norm::K)?;
        let (kh, vh) = pack(context, &k, &v)?;
        let index = append(
            context,
            &raw,
            weights.index_k_norm(),
            &prior.raw_prior()?,
            p,
            norms.map(|v| v[3]),
        )?;
        let pending = QsaPending::new(prior, input.identity(), &kh, &vh, &index)?;
        let candidate = pending.next.clone();
        let full = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::Q)?;
        let (q, gate) = split(context, &full)?;
        let q = norm(context, &q, weights.q_norm(), Norm::Q, norms.map(|v| v[0]))?;
        let q = rope(context, &q, p, Norm::Q)?;
        let iq = native.take(binding, cache.ok_or(Error::IdentityMismatch)?, txn, layer, input, QsaMatrixRole::IndexQ)?;
        let iq = norm(
            context,
            &iq,
            weights.index_q_norm(),
            Norm::Index,
            norms.map(|v| v[2]),
        )?;
        let iq = rope(context, &iq, p, Norm::Index)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let cache = if combined_qsa_observer::bypass() {
            None
        } else {
            cache
        };
        let ids = if let Some(cache) = cache {
            cache.qsa_select(binding, context, &candidate, &iq, p)?
        } else {
            select(context, &candidate.score_keys()?, &candidate.0.dead, &iq, p)?
        };
        validate_ids(&ids, pos.get() + 1)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        combined_qsa_observer::selected(cache.is_some());

        Ok(QsaPrepared {
            binding: binding.identity(),
            identity: input.identity(),
            q,
            gate,
            ids,
            candidate,
            weights,
            pending: Some(pending),
        })
    }
}
