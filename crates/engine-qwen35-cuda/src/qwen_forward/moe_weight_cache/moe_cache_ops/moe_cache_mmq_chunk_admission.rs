//! MMQ chunk admission and workspace access of the MoE cache: checks every triplet of a chunk against the kind
//! admission policy before quantization, cache fill or a gate/up kernel runs, and lends the MMQ workspace and the
//! three whole weights of a triplet. A refused triplet declines the whole chunk.

use super::{
    BoundExpert, Context, Error, MmqChunkAdmission, MmqChunkRequest, MmqFormat, MmqRoutingPolicy, MmqWeights,
    MmqWorkspace, ModelBinding, MoeMatrixRole, MoeWeightCache, MoeWeightDescriptor, Rc, Result, binding_error,
    driver_error, dual_layout, integer_iq3_triplet, original_dual_layout, original_mmq_triplet,
};

/// Every triplet of the window passes the policy's kind admission; the first refused one declines the whole chunk.
fn admit_triplets(
    triplets: &[[MoeWeightDescriptor; 3]],
    (rows, selected): (usize, usize),
    original_prompt: bool,
) -> Result<bool> {
    if triplets.len() != rows.checked_mul(selected).ok_or(Error::Overflow)? {
        return Err(Error::InvalidDimension);
    }
    for keys in triplets {
        if !(if original_prompt { original_mmq_triplet(keys)? } else { integer_iq3_triplet(keys)? }) {
            return Ok(false);
        }
    }
    Ok(true)
}

impl<'ctx> MoeWeightCache<'ctx> {
    #[cfg(test)]
    pub(in crate::qwen_forward) fn note_test_mmq_dispatch(&self, resident: bool, rows: usize) {
        let (layers, columns, fallback) = self.mmq_dispatch_witness.get();
        self.mmq_dispatch_witness.set(if resident {
            (layers + 1, columns + rows as u64 * 10, fallback)
        } else {
            (layers, columns, fallback + 1)
        });
    }
    /// Stable actor-owned context, admitted against the actual transaction's
    /// context pointer. Never extend a short session/closure reference.
    pub(in super::super::super) fn mmq_context(
        &self,
        binding: &ModelBinding,
        observed: &Context<'_>,
    ) -> Result<&'ctx Context<'ctx>> {
        self.validate(binding, observed)?;
        Ok(self.context)
    }
    pub(in super::super) fn weight_layout(&self, key: MoeWeightDescriptor) -> Result<Option<(MmqFormat, usize)>> {
        if self.original_prompt_mmq { original_dual_layout(key) } else { dual_layout(key) }
    }
    pub(in super::super::super) fn has_original_prompt_mmq(&self) -> bool {
        self.original_prompt_mmq
    }
    /// Root's selected adaptive capacity factory calls this before any routed
    /// prefix/adaptive publication. Same actual workspace, no second experiment.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn admit_original_expert_groups(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        capacity: u32,
    ) -> Result<()> {
        self.validate(binding, context)?;
        if !self.original_prompt_mmq || !self.main.is_empty() || self.main_bytes != 0 || self.adaptive.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let workspace = self.mmq_workspace.as_mut().ok_or(Error::IdentityMismatch)?;
        if binding.has_q8_routed_experts().map_err(binding_error)? {
            workspace.serve_q8_routed_experts();
        }
        workspace.enable_original_expert_groups(capacity).map_err(driver_error)?;
        self.room(0)?;
        self.validate(binding, context)
    }

    pub(in super::super::super) fn requires_iq3_mmq_admission(&self) -> bool {
        self.mmq_policy == MmqRoutingPolicy::NativeIntegerIq3
    }
    /// Called only after every phase row and existing kind admission has been
    /// checked. The new policy additionally verifies every actual descriptor
    /// before activation quantization, cache fill, or a GU kernel can run.
    pub(in super::super::super) fn admit_mmq_chunk(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        request: MmqChunkRequest<'_>,
    ) -> Result<Option<MmqChunkAdmission>> {
        let MmqChunkRequest { row_count: rows, triplets, original_prompt } = request;
        self.validate(binding, context)?;
        self.check_mmq_chunk_shape(rows, original_prompt)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if self.adaptive.is_some() && !original_prompt {
            return Ok(None);
        }
        let counts = (rows, binding.routed_shape().selected);
        let policy_admits = original_prompt || self.requires_iq3_mmq_admission();
        if policy_admits && !admit_triplets(triplets, counts, original_prompt)? {
            return Ok(None);
        }
        Ok(Some(MmqChunkAdmission { owner: Rc::clone(&self.mmq_owner), policy: self.mmq_policy, original_prompt }))
    }
    fn check_mmq_chunk_shape(&self, rows: usize, original_prompt: bool) -> Result<()> {
        if !(if original_prompt { 1..=64 } else { 2..=64 }).contains(&rows)
            || self.mmq_workspace.is_none()
            || (original_prompt && !self.original_prompt_mmq)
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
    pub(in super::super::super) fn with_mmq_workspace<T>(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        admission: &MmqChunkAdmission,
        execute: impl FnOnce(&mut Self, &mut MmqWorkspace<'ctx>) -> Result<T>,
    ) -> Result<T> {
        self.validate(binding, context)?;
        if !Rc::ptr_eq(&self.mmq_owner, &admission.owner)
            || admission.policy != self.mmq_policy
            || (admission.original_prompt && !self.original_prompt_mmq)
        {
            return Err(Error::IdentityMismatch);
        }
        let mut workspace = self.mmq_workspace.take().ok_or(Error::IdentityMismatch)?;
        let result = execute(self, &mut workspace);
        self.mmq_workspace = Some(workspace);
        if context.is_poisoned() || matches!(&result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    /// Hold all three real immutable cache entries simultaneously. Staging
    /// uses their original binding descriptors and padded charge once; a
    /// missing/evicted descriptor refuses, never manufactures a weight view.
    pub(in super::super::super) fn with_mmq_triplet<T>(
        &mut self,
        expert: BoundExpert<'_>,
        original_prompt: bool,
        execute: impl FnOnce(&MmqWeights<'ctx>, &MmqWeights<'ctx>, &MmqWeights<'ctx>) -> Result<T>,
    ) -> Result<T> {
        if original_prompt && !self.original_prompt_mmq {
            return Err(Error::IdentityMismatch);
        }
        if original_prompt || self.requires_iq3_mmq_admission() {
            return self.with_integer_mmq_triplet(expert, original_prompt, execute);
        }
        self.with_native_mmq_triplet(expert, execute)
    }
    fn with_native_mmq_triplet<T>(
        &mut self,
        expert: BoundExpert<'_>,
        execute: impl FnOnce(&MmqWeights<'ctx>, &MmqWeights<'ctx>, &MmqWeights<'ctx>) -> Result<T>,
    ) -> Result<T> {
        let BoundExpert { binding, weights, selection } = expert;
        self.validate(binding, self.context)?;
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let mut keys = Vec::new();
        keys.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for role in roles {
            let _ = self.matrix(binding, weights, selection, role)?;
            keys.push(binding.moe_weight_descriptor(weights, selection, role).map_err(binding_error)?);
        }
        execute(self.mmq_owner(&keys[0])?, self.mmq_owner(&keys[1])?, self.mmq_owner(&keys[2])?)
    }
}
