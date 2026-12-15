//! Session resources of the MTP drafter shared with SessionState: retains and validates the rope tables and module,
//! builds the rope plan (addresses, aliasing checks, kernel arguments), and loads the sealed session assets.

use super::{
    BufferHandle, Cell, Context, DeviceBuffer, Error, F, FA, FM, OriginalMtpRopeForm, OriginalMtpSessionPlan,
    OriginalMtpSessionResources, OriginalMtpSessionRopePlan, Rc, Result, SESSION_LEGACY_ASSET_PIN,
    SESSION_LEGACY_ENTRIES, SESSION_NATIVE_ASSET_PIN, SESSION_NATIVE_ENTRIES, SessionOwned, checked, combine,
};

/// How the session rope is computed: the table form and the six float constants of the rope scaling.
#[derive(Clone, Copy)]
pub(crate) struct OriginalMtpRopeSetting {
    pub(crate) form: OriginalMtpRopeForm,
    pub(crate) constants: [f32; 6],
}

/// The session owner's rope tables: the shared allocation, the byte offsets of the cos and sin tables inside it, and
/// the optional mrope table.
pub(crate) struct OriginalMtpRopeTables<'ctx> {
    pub(crate) tables: Rc<DeviceBuffer<'ctx>>,
    pub(crate) table_offsets: [usize; 2],
    pub(crate) mrope: Option<Rc<DeviceBuffer<'ctx>>>,
}

/// A byte offset into a shared device buffer: where a rope operand (the rotated data or its position slots) starts.
pub(crate) struct OffsetBuffer<'ctx> {
    pub(crate) buffer: Rc<DeviceBuffer<'ctx>>,
    pub(crate) offset: usize,
}

impl<'ctx> OriginalMtpSessionResources<'ctx> {
    /// Crate-private intake called only from the real SessionState owner. Tables
    /// must be that owner's existing primary allocation, not newly generated data.
    pub(crate) fn retain_primary(
        context: &'ctx Context<'ctx>,
        plan: OriginalMtpSessionPlan,
        primary: usize,
        setting: OriginalMtpRopeSetting,
        rope_tables: OriginalMtpRopeTables<'ctx>,
    ) -> Result<Self> {
        let OriginalMtpRopeSetting { form, constants } = setting;
        let OriginalMtpRopeTables { tables, table_offsets, mrope } = rope_tables;
        Self::check_primary(primary, &constants)?;
        Self::check_plan(&plan)?;
        Self::check_tables(context, &plan, &tables, table_offsets, mrope.as_ref())?;
        let asset = Self::sealed_asset(form)?;
        let mut owned = SessionOwned {
            context,
            plan,
            primary,
            form,
            constants,
            tables,
            table_offsets,
            mrope,
            module: None,
            failed: Cell::new(false),
        };
        owned.module = Some(Self::load_module(context, form, asset)?);
        Ok(Self { inner: Rc::new(owned) })
    }
    fn check_primary(primary: usize, constants: &[f32; 6]) -> Result<()> {
        if primary >= 12
            || constants.iter().any(|v| !v.is_finite())
            || constants[0] <= 0.0
            || constants[1] <= 0.0
            || constants[5] <= 0.0
        {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(())
    }
    fn check_plan(plan: &OriginalMtpSessionPlan) -> Result<()> {
        // All pure plans are reconstructed to refuse forged inconsistent charges.
        let expected = OriginalMtpSessionPlan::from_primary(
            plan.max_cells,
            plan.experts_per_token,
            plan.max_t,
            plan.window as i64,
        )?;
        if plan.attention_capacity != expected.attention_capacity
            || plan.shared_rope_bytes != expected.shared_rope_bytes
            || plan.canonical_host_bytes != expected.canonical_host_bytes
            || plan.ring_cells != expected.ring_cells
            || plan.page_count != expected.page_count
            || plan.ring_slots != expected.ring_slots
            || plan.resident_slots != expected.resident_slots
        {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    fn check_tables(
        context: &Context<'_>,
        plan: &OriginalMtpSessionPlan,
        tables: &Rc<DeviceBuffer<'ctx>>,
        table_offsets: [usize; 2],
        mrope: Option<&Rc<DeviceBuffer<'ctx>>>,
    ) -> Result<()> {
        checked(context, tables, tables.bytes)?;
        let whole = tables.handle.ok_or(Error::ContextPoisoned)?;
        let ch = whole.checked_subspan(tables.bytes, table_offsets[0], plan.shared_rope_bytes)?;
        let sh = whole.checked_subspan(tables.bytes, table_offsets[1], plan.shared_rope_bytes)?;
        if ch.overlaps(plan.shared_rope_bytes, sh, plan.shared_rope_bytes) {
            return Err(Error::OutputAliasesInput);
        }
        if let Some(m) = mrope {
            Self::check_mrope(context, plan, m, [ch, sh])?;
        }
        Ok(())
    }
    fn check_mrope(
        context: &Context<'_>,
        plan: &OriginalMtpSessionPlan,
        m: &Rc<DeviceBuffer<'ctx>>,
        tables: [BufferHandle; 2],
    ) -> Result<()> {
        checked(context, m, plan.max_cells.checked_mul(12).ok_or(Error::InvalidSize)?)?;
        let h = m.handle.ok_or(Error::ContextPoisoned)?;
        if tables.iter().any(|t| h.overlaps(m.bytes, *t, plan.shared_rope_bytes)) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(())
    }
    fn sealed_asset(form: OriginalMtpRopeForm) -> Result<&'static [u8]> {
        let asset =
            if form == OriginalMtpRopeForm::LegacyTable { session_legacy_asset() } else { session_native_asset() }
                .ok_or(Error::UnsupportedQwenOperation)?;
        if asset.windows(8).any(|w| w == b"UNSEALED") {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(asset)
    }
    fn load_module(context: &'ctx Context<'ctx>, form: OriginalMtpRopeForm, asset: &'static [u8]) -> Result<FM> {
        let g = context.enter().inspect_err(|_| {
            context.poison();
            context.retain_driver();
        })?;
        let loaded = FM::load(
            asset,
            if form == OriginalMtpRopeForm::LegacyTable { SESSION_LEGACY_ENTRIES } else { SESSION_NATIVE_ENTRIES },
        );
        let pop = g.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
            if let Ok(m) = loaded {
                std::mem::forget(m);
                return combine(Ok(()), pop).map(|()| unreachable!());
            }
            return combine(loaded.map(|_| ()), pop).map(|()| unreachable!());
        }
        loaded
    }
    pub fn plan(&self) -> OriginalMtpSessionPlan {
        self.inner.plan
    }
    pub fn primary_ordinal(&self) -> usize {
        self.inner.primary
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<SessionOwned<'ctx>>() + self.inner.module.as_ref().map_or(0, FM::metadata_bytes)
    }
    /// Actual table owners are shared with SessionState, not a new MTP allocation.
    pub fn additional_device_bytes(&self) -> usize {
        0
    }
    pub(crate) fn plan_rope(
        &self,
        data: OffsetBuffer<'ctx>,
        positions: OffsetBuffer<'ctx>,
        heads: usize,
    ) -> Result<OriginalMtpSessionRopePlan<'ctx>> {
        let (dh, ph) = self.rope_spans(&data, heads, &positions)?;
        let (data, positions) = (data.buffer, positions.buffer);
        let (mt, cos, sin) = self.rope_tables()?;
        let args = self.rope_args(dh.qwen_address(), ph.qwen_address(), heads, [mt, cos, sin])?;
        Ok(OriginalMtpSessionRopePlan { session: Rc::clone(&self.inner), data, positions, args, heads })
    }
    fn rope_spans(
        &self,
        data: &OffsetBuffer<'ctx>,
        heads: usize,
        positions: &OffsetBuffer<'ctx>,
    ) -> Result<(BufferHandle, BufferHandle)> {
        let (dh, ph) = self.rope_handles(data, heads, positions)?;
        self.reject_rope_alias(dh, ph, heads)?;
        Ok((dh, ph))
    }
    fn rope_handles(
        &self,
        data: &OffsetBuffer<'ctx>,
        heads: usize,
        positions: &OffsetBuffer<'ctx>,
    ) -> Result<(BufferHandle, BufferHandle)> {
        let (data, offset) = (&data.buffer, data.offset);
        let (positions, position_offset) = (&positions.buffer, positions.offset);
        self.validate_context(self.inner.context)?;
        if !matches!(heads, 2 | 24) {
            return Err(Error::InvalidProjectionShape);
        }
        checked(self.inner.context, data, data.bytes)?;
        checked(self.inner.context, positions, positions.bytes)?;
        let dh = data.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(data.bytes, offset, heads * 256 * 4)?;
        let ph = positions.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(
            positions.bytes,
            position_offset,
            heads * 4,
        )?;
        Ok((dh, ph))
    }
    fn reject_rope_alias(&self, dh: BufferHandle, ph: BufferHandle, heads: usize) -> Result<()> {
        if !dh.qwen_address().is_multiple_of(16)
            || !ph.qwen_address().is_multiple_of(4)
            || dh.overlaps(heads * 256 * 4, ph, heads * 4)
        {
            return Err(Error::OutputAliasesInput);
        }
        for source in std::iter::once(&self.inner.tables).chain(self.inner.mrope.iter()) {
            if dh.overlaps(heads * 256 * 4, source.handle.ok_or(Error::ContextPoisoned)?, source.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    /// Device addresses of the mrope table (0 when absent) and the cos and sin tables.
    fn rope_tables(&self) -> Result<(u64, u64, u64)> {
        let mt = self
            .inner
            .mrope
            .as_ref()
            .map(|b| b.handle.map(|h| h.qwen_address()).ok_or(Error::ContextPoisoned))
            .transpose()?
            .unwrap_or(0);
        let whole = self.inner.tables.handle.ok_or(Error::ContextPoisoned)?;
        let cos = whole
            .checked_subspan(self.inner.tables.bytes, self.inner.table_offsets[0], self.inner.plan.shared_rope_bytes)?
            .qwen_address();
        let sin = whole
            .checked_subspan(self.inner.tables.bytes, self.inner.table_offsets[1], self.inner.plan.shared_rope_bytes)?
            .qwen_address();
        Ok((mt, cos, sin))
    }
    fn rope_args(&self, data: u64, positions: u64, heads: usize, tables: [u64; 3]) -> Result<FA> {
        let [theta, fs, lo, hi, ext, ms] = self.inner.constants;
        let [mt, cos, sin] = tables;
        FA::new(vec![
            F::U64(data),
            F::U64(data),
            F::I32(heads as i32),
            F::I32(256),
            F::I32(64),
            F::F32(theta),
            F::F32(fs),
            F::F32(lo),
            F::F32(hi),
            F::F32(ext),
            F::F32(ms),
            F::U64(positions),
            F::U64(mt),
            F::Words3([cos, sin, self.inner.plan.max_cells as u64]),
        ])
    }
}
pub(super) fn session_native_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(
        concat!(include_str!("../../../../../../mtp_original_session_native_rope.ptx"), "\0").as_bytes(),
        SESSION_NATIVE_ASSET_PIN,
    )
}
pub(super) fn session_legacy_asset() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(
        concat!(include_str!("../../../../../../mtp_original_session_legacy_rope.ptx"), "\0").as_bytes(),
        SESSION_LEGACY_ASSET_PIN,
    )
}
impl SessionOwned<'_> {
    fn check_live(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if c.is_poisoned() || self.failed.get() || self.module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    pub(super) fn validate(&self, c: &Context<'_>) -> Result<()> {
        self.check_live(c)?;
        checked(c, &self.tables, self.tables.bytes)?;
        let whole = self.tables.handle.ok_or(Error::ContextPoisoned)?;
        for offset in self.table_offsets {
            whole.checked_subspan(self.tables.bytes, offset, self.plan.shared_rope_bytes)?;
        }
        if let Some(m) = &self.mrope {
            checked(c, m, self.plan.max_cells * 12)?;
        }
        Ok(())
    }
}
