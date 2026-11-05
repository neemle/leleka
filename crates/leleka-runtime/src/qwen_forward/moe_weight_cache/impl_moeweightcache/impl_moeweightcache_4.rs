//! Moved out of the parent module by STRA-338: impl MoeWeightCache (4).

#[allow(unused_imports)]
use super::*;


impl<'ctx> MoeWeightCache<'ctx> {
    /// Source-descriptor admission precedes all fills. Requested entries cannot
    /// evict one another; every actual weight remains immutably borrowed until
    /// the closed driver's completion/readback has consumed the result.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super::super) fn compose_target_shared_tail(
        &mut self,
        binding: &ModelBinding,
        context: &Context<'_>,
        weights: &MoeExpertWeights,
        identity: super::super::super::contract::TokenLayer,
        activation: &DeviceBuffer<'_>,
        packed: &DeviceBuffer<'_>,
        route: &[f32; 10],
    ) -> Result<Box<[f32]>> {
        self.validate(binding, context)?;
        if !weights.matches(&binding.identity(), identity.layer().get()) {
            return Err(Error::IdentityMismatch);
        }
        let roles = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down];
        let keys = [
            binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Shared, roles[0])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Shared, roles[1])
                .map_err(binding_error)?,
            binding
                .moe_weight_descriptor(weights, MoeExpertSelection::Shared, roles[2])
                .map_err(binding_error)?,
            binding
                .moe_shared_scalar_descriptor(weights)
                .map_err(binding_error)?,
        ];
        super::super::super::shared_expert_workspace::validate_descriptors(&keys)?;
        for (index, key) in keys.iter().enumerate() {
            let _ = self.main_entry_protected(*key, &keys, || {
                if index == 3 {
                    binding.moe_shared_scalar(weights).map_err(binding_error)
                } else {
                    Ok(binding
                        .moe_expert_block(
                            weights,
                            MoeExpertSelection::Shared,
                            roles[index],
                            0,
                            key.rows,
                        )
                        .map_err(binding_error)?
                        .into_bytes())
                }
            })?;
        }
        self.validate(binding, context)?;
        let entries = &self.main;
        let raw = |index: usize| -> Result<&DeviceBuffer<'ctx>> {
            let entry = entries.get(&keys[index]).ok_or(Error::IdentityMismatch)?;
            if entry.charged_bytes != keys[index].bytes {
                return Err(Error::IdentityMismatch);
            }
            match &entry.weight {
                EncodedWeight::Raw(buffer) => Ok(buffer),
                EncodedWeight::Dual(_, _) => Err(Error::IdentityMismatch),
            }
        };
        let buffers = [raw(0)?, raw(1)?, raw(2)?, raw(3)?];
        let result = self
            .target_shared
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .compose(
                binding,
                &self.mmq_owner,
                context,
                identity,
                &keys,
                buffers,
                activation,
                packed,
                route,
            );
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        if result.is_ok() {
            #[cfg(test)]
            self.shared_tail_witness
                .set(self.shared_tail_witness.get().saturating_add(1));
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub(in super::super::super) fn compose_fixed_mtp_experts(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        frame: &super::super::super::mtp::MtpFrame,
        session: &super::super::super::session::QwenSession<'_>,
        bank: &DeviceBuffer<'_>,
        shared: [&DeviceBuffer<'_>; 4],
        mixed: &[f32],
        ids: [u32; 10],
        weights: [f32; 10],
        failed: Rc<Cell<bool>>,
    ) -> Result<Box<[f32]>> {
        self.validate(binding, context)?;
        frame.validate(binding, session)?;
        if !self.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        // Admit only these actual cache-owned immutable draft weight owners.
        // No second descriptor/source read or hit-counter mutation is needed.
        if self
            .bank
            .as_ref()
            .is_none_or(|actual| !std::ptr::eq(&**actual, bank))
        {
            return Err(Error::IdentityMismatch);
        }
        for (role, buffer) in [
            MtpRole::SharedGate,
            MtpRole::SharedUp,
            MtpRole::SharedDown,
            MtpRole::SharedScalar,
        ]
        .into_iter()
        .zip(shared)
        {
            let actual = self
                .dense
                .iter()
                .find(|entry| entry.role == role)
                .ok_or(Error::IdentityMismatch)?;
            if !std::ptr::eq(&*actual.buffer, buffer) {
                return Err(Error::IdentityMismatch);
            }
        }
        let mut slot = self
            .mtp_experts
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let result = slot.as_mut().ok_or(Error::IdentityMismatch)?.compose(
            binding,
            &self.mmq_owner,
            context,
            frame,
            session,
            bank,
            shared,
            mixed,
            ids,
            weights,
            Rc::clone(&failed),
        );
        if failed.get() || context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super::super) fn has_mtp_kv_ring(&self) -> Result<bool> {
        let slot = self
            .mtp_kv
            .try_borrow()
            .map_err(|_| Error::IdentityMismatch)?;
        Ok(slot.is_some())
    }
    pub(in super::super::super) fn prepare_mtp_kv(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        next: &super::super::super::mtp::DenseKv,
        frame: &super::super::super::mtp::MtpFrame,
    ) -> Result<()> {
        self.validate(binding, context)?;
        let mut slot = self
            .mtp_kv
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let result = slot.as_mut().ok_or(Error::IdentityMismatch)?.prepare(
            binding,
            context,
            &self.mmq_owner,
            next,
            frame,
        );
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super::super) fn attend_mtp_kv(
        &self,
        binding: &ModelBinding,
        context: &Context<'_>,
        next: &super::super::super::mtp::DenseKv,
        frame: &super::super::super::mtp::MtpFrame,
        query: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.prepare_mtp_kv(binding, context, next, frame)?;
        let mut slot = self
            .mtp_kv
            .try_borrow_mut()
            .map_err(|_| Error::IdentityMismatch)?;
        let result = slot.as_mut().ok_or(Error::IdentityMismatch)?.attend(
            query,
            output,
            u32::try_from(frame.position().get()).map_err(|_| Error::Overflow)?,
        );
        if context.is_poisoned() || matches!(result, Err(Error::CudaExecution)) {
            self.failed.set(true);
        }
        result
    }
    pub(in super::super) fn assemble_mmq(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        workspace: MmqWorkspace<'ctx>,
    ) -> Result<Self> {
        Self::assemble_mmq_with_mtp_experts(binding, context, workspace, true)
    }
    pub(in super::super) fn assemble_mmq_with_mtp_experts(
        binding: &ModelBinding,
        context: &'ctx Context<'ctx>,
        workspace: MmqWorkspace<'ctx>,
        mtp_experts: bool,
    ) -> Result<Self> {
        if !room_fits(context.allocated_bytes(), context.budget_bytes(), 0, 0) {
            let _ = workspace.close();
            return Err(Error::InputAllocation);
        }
        match Self::new_with_mtp_experts(binding, context, mtp_experts) {
            Ok(mut cache) => {
                cache.mmq_workspace = Some(workspace);
                Ok(cache)
            }
            Err(primary) => {
                let _ = workspace.close();
                Err(primary)
            }
        }
    }
    /// Cache-local observation of completed producers, never dispatch intent.
    #[cfg(test)]
    pub(in crate::qwen_forward) fn test_mmq_dispatch_witness(&self) -> (u64, u64, u64) {
        self.mmq_dispatch_witness.get()
    }
}
