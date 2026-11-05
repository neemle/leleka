//! Moved out of the parent module by STRA-338: impl OriginalDeviceBlock, impl Context, impl OriginalDeviceResidual, impl OriginalDeviceGrRead, impl OriginalDeviceGrRead.

#[allow(unused_imports)]
use super::*;

impl OriginalDeviceBlock<'_, '_, '_> {
    pub fn lease_identity(&self) -> crate::OriginalPromptLeaseIdentity {
        self.read.lease_identity()
    }
}

impl<'ctx> Context<'ctx> {
    pub fn original_prompt_device(
        &'ctx self,
        capacity: usize,
        mode: PleBf16Mode,
        profile: GrNativeProfile,
    ) -> Result<OriginalPromptDevice<'ctx>> {
        OriginalPromptDevice::new(self, capacity, mode, profile)
    }
    pub fn original_ple_history(&'ctx self, prior: &[f32]) -> Result<OriginalPleHistory<'ctx>> {
        if prior.len() != 92160 {
            return Err(Error::InvalidQwenShape);
        }
        if prior.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("PLE prior"));
        }
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = 368640usize
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if self
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|x| x > self.budget_bytes())
            || self.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let staging = encode(prior)?;
        let mut buffer = self.allocate(368640)?;
        if let Err(e) = buffer.copy_from_owned(staging) {
            let _ = buffer.release();
            return Err(e);
        }
        Ok(OriginalPleHistory {
            context: self,
            buffer: Some(buffer),
            failed: false,
        })
    }
}
impl<'arena, 'loan, 'ctx> OriginalDeviceResidual<'arena, 'loan, 'ctx> {
    /// Test-only: a residual over a bare row lease (the GPU short-prompt probe has no model rows).
    #[cfg(test)]
    pub(crate) fn for_probe(lease: OriginalPromptRows<'arena, 'loan, 'ctx>) -> Self {
        Self { lease }
    }
    pub(crate) fn lease(&self) -> &OriginalPromptRows<'arena, 'loan, 'ctx> {
        &self.lease
    }
    pub fn rows(&self) -> usize {
        self.lease.rows()
    }
    pub fn context_matches(&self, c: &Context<'_>) -> bool {
        std::ptr::eq(c, self.lease.context())
    }
    pub(crate) fn lease_mut(&mut self) -> &mut OriginalPromptRows<'arena, 'loan, 'ctx> {
        &mut self.lease
    }
    pub fn lease_identity(&self) -> crate::original_prefill_arena::OriginalPromptLeaseIdentity {
        self.lease.lease_identity()
    }
    /// Consume the actual retained lease only after Root validated the genuine
    /// preview identity and draft receipt. No second host row read occurs.
    /// Look at every deferred guard status now (LELEKA_PREFILL_DEFER_GUARDS; a no-op when nothing is deferred). The runtime calls it
    /// before it seals a phase whose rows stay on the device.
    pub fn resolve_guards(&self) -> Result<()> {
        crate::deferred_status::resolve(self.lease.context())
    }
    pub fn finish_after_preview(mut self) -> Result<()> {
        if self.lease.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.lease.drain()
    }
    /// Return this same genuine parent loan to a closed global-stream scope.
    /// The scope still owns its issuer join and final copy/compute drain; this
    /// local fence does not certify that those independent streams completed.
    pub fn into_rows_after_preview(mut self) -> Result<OriginalPromptRows<'arena, 'loan, 'ctx>> {
        if self.lease.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        self.lease.drain()?;
        Ok(self.lease)
    }
    /// Nonconsuming true device read; Root authenticates Final phase + lease.
    pub fn read_prompt_row(&mut self, index: usize) -> Result<Box<[f32]>> {
        if index >= self.lease.rows() || self.lease.is_failed() {
            return Err(Error::InvalidQwenShape);
        }
        self.lease.drain()?;
        let context = self.lease.context();
        let (handle, span_bytes) = self.lease.common_span(S::R)?;
        let row = handle.checked_subspan(
            span_bytes,
            index.checked_mul(40960).ok_or(Error::InvalidSize)?,
            40960,
        )?;
        let mut raw = bytes(40960)?;
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.lease.mark_failed();
                context.retain_driver();
                return Err(error);
            }
        };
        let operation = context.driver.api.copy_to(row, &mut raw);
        let drain = context.driver.api.synchronize();
        let restore = guard.finish();
        if operation.is_err() || drain.is_err() || restore.is_err() {
            self.lease.mark_failed();
        }
        if drain.is_err() || restore.is_err() {
            std::mem::forget(raw);
            context.retain_driver();
            return combine(combine(operation, drain), restore)
                .map(|()| unreachable!("failed final row drain"));
        }
        combine(combine(operation, drain), restore)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(10240)
            .map_err(|_| Error::HostAllocation)?;
        values.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        );
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original final prompt row"));
        }
        Ok(values.into_boxed_slice())
    }
    /// Actual final prompt row at a canonical host handoff. This consumes the
    /// physical lease; it cannot be used as an intermediate layer certificate.
    /// The runtime authenticates the final phase and requested row separately.
    pub fn finish_prompt_row(mut self, index: usize) -> Result<Box<[f32]>> {
        if index >= self.lease.rows() || self.lease.is_failed() {
            return Err(Error::InvalidQwenShape);
        }
        self.lease.drain()?;
        let context = self.lease.context();
        let (handle, span_bytes) = self.lease.common_span(S::R)?;
        let row = handle.checked_subspan(
            span_bytes,
            index.checked_mul(40960).ok_or(Error::InvalidSize)?,
            40960,
        )?;
        let mut raw = bytes(40960)?;
        let guard = match context.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.lease.mark_failed();
                context.retain_driver();
                return Err(error);
            }
        };
        let operation = context.driver.api.copy_to(row, &mut raw);
        let drain = context.driver.api.synchronize();
        let restore = guard.finish();
        if operation.is_err() || drain.is_err() || restore.is_err() {
            self.lease.mark_failed();
        }
        if drain.is_err() || restore.is_err() {
            std::mem::forget(raw);
            context.retain_driver();
            return combine(combine(operation, drain), restore)
                .map(|()| unreachable!("failed final row drain"));
        }
        combine(combine(operation, drain), restore)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(10240)
            .map_err(|_| Error::HostAllocation)?;
        values.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        );
        if values.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original final prompt row"));
        }
        Ok(values.into_boxed_slice())
    }
}
impl<'arena, 'loan, 'ctx> OriginalDeviceGrRead<'arena, 'loan, 'ctx> {
    pub fn rows(&self) -> usize {
        self.lease.rows()
    }
    pub fn context_matches(&self, c: &Context<'_>) -> bool {
        std::ptr::eq(c, self.lease.context())
    }
    pub fn lease_identity(&self) -> crate::OriginalPromptLeaseIdentity {
        self.lease.lease_identity()
    }
    pub(crate) fn lease(&self) -> &OriginalPromptRows<'arena, 'loan, 'ctx> {
        &self.lease
    }
}
impl<'arena, 'loan, 'ctx> OriginalDeviceGrRead<'arena, 'loan, 'ctx> {
    // Called only after an actual producer wrote Block and drained its complete
    // finite guards. Root's GDN/QSA/MoE adapters retain source/causal provenance.
    pub(crate) fn from_completed_block(self) -> OriginalDeviceBlock<'arena, 'loan, 'ctx> {
        OriginalDeviceBlock { read: self }
    }
}
