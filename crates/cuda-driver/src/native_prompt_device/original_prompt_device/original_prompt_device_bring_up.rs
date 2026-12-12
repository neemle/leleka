//! Construction and validation of the prompt device: checks the pinned PLE/GR PTX, allocates status words, loads the
//! four kernel modules, and checks that leases, spans and weights are live, disjoint and sized before any phase runs.

use super::{
    BufferHandle, Context, DeviceBuffer, Error, GR_ENTRIES, GR_PTX, GR_SHA, GrNativeProfile, KernelModule,
    NativeBatchWorkspace, OriginalDeviceResidual, OriginalPromptDevice, OriginalPromptRows, PACK_PTX, PLE_ENTRIES,
    PLE_PTX, PLE_SHA, PleBf16Mode, RESERVE, Result, S, WeightExtent, combine, encode,
};

const COMMON_ROLES: [S; 12] = [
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
];

/// The precise PLE and GR PTX must be their pinned, NUL-terminated, NUL-free selves and the stage admitted.
fn check_sealed_assets() -> Result<()> {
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
    Ok(())
}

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
        check_sealed_assets()?;
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let required = count.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|x| x > context.budget_bytes())
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self::blank(context, capacity, mode, profile);
        if let Err(e) = owner.init_resources(count) {
            let _ = owner.close();
            return Err(e);
        }
        Ok(owner)
    }
    fn blank(context: &'ctx Context<'ctx>, capacity: usize, mode: PleBf16Mode, profile: GrNativeProfile) -> Self {
        Self {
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
        }
    }
    /// Allocates the status words, loads the four kernel modules under the context guard and re-checks the reserve.
    fn init_resources(&mut self, count: usize) -> Result<()> {
        let context = self.context;
        self.status = Some(context.allocate(count)?);
        let guard = match context.enter() {
            Ok(g) => g,
            Err(e) => {
                context.poison();
                context.retain_driver();
                return Err(e);
            }
        };
        let load = self.load_modules();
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
    }
    fn load_modules(&mut self) -> Result<()> {
        self.pack = Some(KernelModule::load(PACK_PTX, &[c"ple_pack"])?);
        self.ple = Some(KernelModule::load(PLE_PTX, PLE_ENTRIES)?);
        self.gr = Some(KernelModule::load(GR_PTX, GR_ENTRIES)?);
        self.stage = Some(KernelModule::load(crate::prefill_stage::PTX, crate::prefill_stage::ENTRIES)?);
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.status.as_ref().map_or(0, DeviceBuffer::len)
    }
    /// The widths and counts of the model this device's context runs.
    pub(in super::super) fn dims(&self) -> crate::Dims {
        self.context.dims()
    }
    /// The hyper-connection and PLE sizes of the model; refused for a shape no kernel is compiled for.
    pub(in super::super) fn shape(&self) -> Result<crate::OriginalHcShape> {
        crate::OriginalHcShape::of(self.dims())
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
        self.check_live(rows)?;
        workspace.validate_context(self.context)?;
        workspace.reject_alias(self.status()?, self.capacity * 40)?;
        // All whole common spans used by this owner must be actual disjoint
        // arena spans, not fresh handles minted from addresses.
        self.roles_clear_of_status(rows, workspace, &COMMON_ROLES)?;
        if self.profile == GrNativeProfile::HighAndLow {
            self.roles_clear_of_status(rows, workspace, &[S::XLow, S::LoLow])?;
            self.roles_clear_of_status(rows, workspace, &[S::MixedLow, S::MixedLow])?;
        }
        Ok(())
    }
    fn check_live(&self, rows: &OriginalPromptRows<'_, '_, '_>) -> Result<()> {
        if self.is_failed() || rows.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self.context, rows.context()) {
            return Err(Error::ContextMismatch);
        }
        if rows.rows() > self.capacity {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Each role's whole span must be a workspace-clear arena span disjoint from the status words.
    fn roles_clear_of_status(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        roles: &[S],
    ) -> Result<()> {
        for &role in roles {
            let (h, n) = rows.common_span(role)?;
            workspace.reject_alias(h, n)?;
            if h.overlaps(n, self.status()?, self.capacity * 40) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    pub(in super::super) fn span(rows: &OriginalPromptRows<'_, '_, '_>, role: S, width: usize) -> Result<BufferHandle> {
        let (h, n) = rows.common_span(role)?;
        h.checked_subspan(n, 0, rows.rows().checked_mul(width).ok_or(Error::InvalidSize)?)
    }
    pub(in super::super) fn weight(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        workspace: &NativeBatchWorkspace<'_>,
        b: &DeviceBuffer<'_>,
        extent: WeightExtent,
    ) -> Result<BufferHandle> {
        let WeightExtent { size, alignment } = extent;
        let h = self.weight_handle(b, size, alignment)?;
        workspace.reject_alias(h, size)?;
        if h.overlaps(size, self.status()?, self.capacity * 40) {
            return Err(Error::OutputAliasesInput);
        }
        self.weight_clear_of_roles(rows, h, size, &COMMON_ROLES)?;
        if self.profile == GrNativeProfile::HighAndLow {
            self.weight_clear_of_roles(rows, h, size, &[S::XLow, S::LoLow, S::MixedLow])?;
        }
        Ok(h)
    }
    /// The weight must belong to this context, have exactly `size` bytes and a valid extent.
    fn weight_handle(&self, b: &DeviceBuffer<'_>, size: usize, alignment: u64) -> Result<BufferHandle> {
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != size {
            if crate::driver_errors_traced() {
                eprintln!("prompt device weight has {} bytes, the model shape wants {size}", b.bytes);
            }
            return Err(Error::InvalidQwenShape);
        }
        let h = b.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(size, alignment)?;
        Ok(h)
    }
    fn weight_clear_of_roles(
        &self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        h: BufferHandle,
        size: usize,
        roles: &[S],
    ) -> Result<()> {
        for &role in roles {
            let (a, n) = rows.common_span(role)?;
            if h.overlaps(size, a, n) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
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
        let dims = self.dims();
        if streams.len() != t * dims.hc_width() || embedding.len() != t * dims.n {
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
