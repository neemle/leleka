//! Moved out of the parent module by STRA-338: impl OriginalPromptDevice.

#[allow(unused_imports)]
use super::*;



impl<'ctx> OriginalPromptDevice<'ctx> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        if !(1..=8192).contains(&capacity) {
            return Err(Error::InvalidQwenShape);
        }
        capacity.checked_mul(40).ok_or(Error::BudgetExceeded)
    }
    pub(in super::super) fn new(
        context: &'ctx Context<'ctx>,
        capacity: usize,
        mode: PleBf16Mode,
        profile: GrNativeProfile,
    ) -> Result<Self> {
        let count = Self::device_bytes(capacity)?;
        // Separate new precise PLE arithmetic asset must be genuinely sealed.
        if PLE_PTX.len() < 2
            || PLE_PTX.last() != Some(&0)
            || PLE_PTX[..PLE_PTX.len() - 1].contains(&0)
            || crate::qwen_ffi::sha256(&PLE_PTX[..PLE_PTX.len() - 1]) != PLE_SHA
            || GR_PTX.len() < 2
            || GR_PTX.last() != Some(&0)
            || GR_PTX[..GR_PTX.len() - 1].contains(&0)
            || crate::qwen_ffi::sha256(&GR_PTX[..GR_PTX.len() - 1]) != GR_SHA
            || crate::prefill_stage::admit().is_err()
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = count.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            context,
            capacity,
            mode,
            profile,
            status: None,
            pack: None,
            ple: None,
            gr: None,
            stage: None,
            stage_scratch: None,
            profile_tag: "prompt",
            failed: false,
        };
        let operation = (|| -> Result<()> {
            owner.status = Some(context.allocate(count)?);
            let guard = match context.enter() {
                Ok(g) => g,
                Err(e) => {
                    context.poison();
                    context.retain_driver();
                    return Err(e);
                }
            };
            let load = (|| -> Result<()> {
                owner.pack = Some(KernelModule::load(PACK_PTX, &[c"ple_pack"])?);
                owner.ple = Some(KernelModule::load(PLE_PTX, PLE_ENTRIES)?);
                owner.gr = Some(KernelModule::load(GR_PTX, GR_ENTRIES)?);
                owner.stage = Some(KernelModule::load(
                    crate::prefill_stage::PTX,
                    crate::prefill_stage::ENTRIES,
                )?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poison();
                context.retain_driver()
            }
            combine(load, pop)?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = operation {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub(in super::super) fn status(&self) -> Result<BufferHandle> {
        if self.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.status.as_ref().ok_or(Error::ContextPoisoned)?;
        if b.len() != self.capacity * 40 || !std::ptr::eq(b.context, self.context) {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(b.len(), 4)?;
        Ok(h)
    }
    pub(in super::super) fn validate(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
    ) -> Result<()> {
        if self.is_failed() || rows.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self.context, rows.context()) {
            return Err(Error::ContextMismatch);
        }
        if rows.rows() > self.capacity {
            return Err(Error::InvalidQwenShape);
        }
        workspace.validate_context(self.context)?;
        workspace.reject_alias(self.status()?, self.capacity * 40)?;
        // All whole common spans used by this owner must be actual disjoint
        // arena spans, not fresh handles minted from addresses.
        for role in [
            S::R,
            S::PleEmbedding,
            S::GrRS,
            S::XHigh,
            S::Lo,
            S::LoHigh,
            S::Gated,
            S::Mixed,
            S::MixedHigh,
            S::MixedHalf,
            S::Inject,
            S::Block,
        ] {
            let (h, n) = rows.common_span(role)?;
            workspace.reject_alias(h, n)?;
            if h.overlaps(n, self.status()?, self.capacity * 40) {
                return Err(Error::OutputAliasesInput);
            }
        }
        for enabled_roles in [
            (
                self.profile == GrNativeProfile::HighAndLow,
                [S::XLow, S::LoLow],
            ),
            (
                self.profile == GrNativeProfile::HighAndLow,
                [S::MixedLow, S::MixedLow],
            ),
        ] {
            if enabled_roles.0 {
                for role in enabled_roles.1 {
                    let (h, n) = rows.common_span(role)?;
                    workspace.reject_alias(h, n)?;
                    if h.overlaps(n, self.status()?, self.capacity * 40) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
            }
        }
        Ok(())
    }
    pub(in super::super) fn span(rows: &OriginalPromptRows<'_, '_, '_>, role: S, width: usize) -> Result<BufferHandle> {
        let (h, n) = rows.common_span(role)?;
        h.checked_subspan(
            n,
            0,
            rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?,
        )
    }
    pub(in super::super) fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        b: &DeviceBuffer<'_>,
        size: usize,
        alignment: u64,
    ) -> Result<BufferHandle> {
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != size {
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(size, alignment)?;
        workspace.reject_alias(h, size)?;
        if h.overlaps(size, self.status()?, self.capacity * 40) {
            return Err(Error::OutputAliasesInput);
        }
        for role in [
            S::R,
            S::PleEmbedding,
            S::GrRS,
            S::XHigh,
            S::Lo,
            S::LoHigh,
            S::Gated,
            S::Mixed,
            S::MixedHigh,
            S::MixedHalf,
            S::Inject,
            S::Block,
        ] {
            let (a, n) = rows.common_span(role)?;
            if h.overlaps(size, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        if self.profile == GrNativeProfile::HighAndLow {
            for role in [S::XLow, S::LoLow, S::MixedLow] {
                let (a, n) = rows.common_span(role)?;
                if h.overlaps(size, a, n) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        Ok(h)
    }
    /// Initial authentic prompt staging only. Later phases never download R.
    pub fn initialize<'arena, 'loan>(
        &mut self,
        lease: OriginalPromptRows<'arena, 'loan, 'ctx>,
        workspace: &mut NativeBatchWorkspace<'ctx>,
        streams: &[f32],
        embedding: &[f32],
    ) -> Result<OriginalDeviceResidual<'arena, 'loan, 'ctx>> {
        self.validate(&lease, workspace)?;
        let t = lease.rows();
        if streams.len() != t * 10240 || embedding.len() != t * 2560 {
            return Err(Error::InvalidQwenShape);
        }
        if streams.iter().chain(embedding).any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("Original prompt input"));
        }
        let s = encode(streams)?;
        let e = encode(embedding)?;
        self.upload_initial(lease, workspace, s, e)
    }
}
