//! Read-side lookups of the MoE cache: a routed or shared matrix, the shared scalar, the MTP bank, matrix and F32
//! rows, and the MTP input workspace admission and completion count. Lookups never fill or evict.

use super::{
    CachedMoeMatrix, Context, DeviceBuffer, Error, MTP_INPUT_WORKSPACE_BYTES, ModelBinding, MoeExpertSelection,
    MoeExpertWeights, MoeMatrixRole, MoeWeightCache, MtpInputWorkspaceOwner, MtpKind, MtpRole, Rc, Result,
    WeightCacheCounters, binding_error,
};

impl<'ctx> MoeWeightCache<'ctx> {
    pub(in super::super::super) fn matrix(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
        selection: MoeExpertSelection,
        role: MoeMatrixRole,
    ) -> Result<CachedMoeMatrix<'_, 'ctx>> {
        self.validate(binding, self.context)?;
        let key = binding.moe_weight_descriptor(weights, selection, role).map_err(binding_error)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.adaptive.is_some() && key.expert.is_some() {
            return self
                .adaptive
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .matrix(binding, key)?
                .ok_or(Error::Unsupported(super::super::super::contract::Stage::MoeExpert));
        }
        self.main_entry(key, || {
            let block = binding
                .moe_expert_block(
                    weights,
                    selection,
                    role,
                    crate::model_binding::weight_binding::MoeRows { first: 0, count: key.rows },
                )
                .map_err(binding_error)?;
            Ok(block.into_bytes())
        })
    }
    pub(crate) fn shared_scalar(
        &mut self,
        binding: &ModelBinding,
        weights: &MoeExpertWeights,
    ) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, self.context)?;
        let key = binding.moe_shared_scalar_descriptor(weights).map_err(binding_error)?;
        match self.main_entry(key, || binding.moe_shared_scalar(weights).map_err(binding_error))? {
            CachedMoeMatrix::Raw(buffer) => Ok(buffer),
            CachedMoeMatrix::Dual(_, _) => Err(Error::IdentityMismatch),
        }
    }
    /// Only the explicit new profile factory calls this before PrefixPlan/preload.
    /// Eligibility uses immutable already-loaded metadata, not a hoisted source check.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in super::super) fn admit_mtp_input_workspace(&mut self, binding: &ModelBinding) -> Result<()> {
        self.validate(binding, self.context)?;
        if !self.main.is_empty() || self.main_bytes != 0 || self.mtp_input_workspace.is_some() {
            return Err(Error::IdentityMismatch);
        }
        if !self.mtp_input_workspace_supported() {
            return Ok(());
        }
        // Actual Context charge is counted once. Both admission predicates leave
        // the independent working reserve; metadata plan sees the eager allocation.
        self.reserve_mmq_transient(binding, self.context, MTP_INPUT_WORKSPACE_BYTES)?;
        self.mtp_input_workspace = Some(Rc::new(MtpInputWorkspaceOwner::new(self.binding.clone(), self.context)?));
        self.room(0)?;
        self.validate(binding, self.context)
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn mtp_input_workspace_supported(&self) -> bool {
        let fc_present = |role: MtpRole| {
            self.dense.iter().any(|entry| {
                entry.role == role && (entry.kind, entry.rows, entry.columns) == (MtpKind::Q8_0, 2560, 2560)
            })
        };
        let norm_present = |(role, words): (MtpRole, usize)| {
            self.dense.iter().any(|entry| {
                entry.role == role
                    && entry.kind == MtpKind::F32
                    && entry.f32.as_ref().is_some_and(|values| values.len() == words)
            })
        };
        [MtpRole::FcEmbedding, MtpRole::FcHidden].into_iter().all(fc_present)
            && [(MtpRole::EmbeddingNorm, 2560), (MtpRole::HiddenNorm, 10240)].into_iter().all(norm_present)
    }
    #[cfg(test)]
    pub(in super::super::super) fn note_mtp_input_completed(&self) {
        self.mtp_input_completions.set(self.mtp_input_completions.get().saturating_add(1));
    }
    #[cfg(test)]
    pub(crate) fn test_mtp_input_completions(&self) -> u64 {
        self.mtp_input_completions.get()
    }
    pub(in super::super::super) fn has_mtp_input_workspace(&self) -> bool {
        self.mtp_input_workspace.is_some()
    }
    pub(in super::super::super) fn mtp_input_workspace_owner(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
    ) -> Result<Rc<MtpInputWorkspaceOwner<'ctx>>> {
        self.validate(binding, context)?;
        let owner = self.mtp_input_workspace.as_ref().ok_or(Error::IdentityMismatch)?;
        if !owner.binding.matches(&binding.identity()) || !std::ptr::eq(owner.context, context) {
            return Err(Error::IdentityMismatch);
        }
        Ok(Rc::clone(owner))
    }
    pub(crate) fn mtp_bank(&self, binding: &ModelBinding, context: &Context<'_>) -> Result<&DeviceBuffer<'ctx>> {
        self.validate(binding, context)?;
        binding.mtp_weights().map_err(binding_error)?.validate_sources(binding).map_err(binding_error)?;
        self.mtp_hits.set(self.mtp_hits.get().saturating_add(1));
        self.bank.as_deref().ok_or(Error::IdentityMismatch)
    }
    pub(crate) fn mtp_matrix(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        role: MtpRole,
    ) -> Result<(MtpKind, usize, usize, &DeviceBuffer<'ctx>)> {
        self.validate(binding, context)?;
        let pack = binding.mtp_weights().map_err(binding_error)?;
        pack.validate_sources(binding).map_err(binding_error)?;
        let entry = self.dense.iter().find(|e| e.role == role).ok_or(Error::IdentityMismatch)?;
        if pack.dense_shape(binding, role).map_err(binding_error)? != (entry.kind, entry.rows, entry.columns) {
            return Err(Error::IdentityMismatch);
        }
        self.mtp_hits.set(self.mtp_hits.get().saturating_add(1));
        Ok((entry.kind, entry.rows, entry.columns, &entry.buffer))
    }
    pub(crate) fn mtp_f32(&self, binding: &ModelBinding, role: MtpRole) -> Result<&[f32]> {
        self.mtp_matrix(binding, self.context, role)?;
        self.dense.iter().find(|e| e.role == role).and_then(|e| e.f32.as_deref()).ok_or(Error::InvalidDimension)
    }
    pub(crate) fn counters(&self) -> WeightCacheCounters {
        let mut counters = self.counters;
        counters.hits = counters.hits.saturating_add(self.mtp_hits.get());
        counters
    }
}
